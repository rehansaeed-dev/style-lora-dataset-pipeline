import argparse
import hashlib
import io
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

from PIL import Image

from style_pipeline.annotate import DatasetError, build_metadata
from style_pipeline.annotate import run as annotate_run
from style_pipeline.batch import run_image_batch
from style_pipeline.check_style import inspect_style
from style_pipeline.infer import apply_trigger, plan_jobs, resolve_float
from style_pipeline.infer import configure as configure_infer
from style_pipeline.infer import run as infer_run
from style_pipeline.io_utils import pending_prompts, write_numbered_prompts
from style_pipeline.manifest import append_jsonl, read_jsonl
from style_pipeline.names import safe_filename_part
from style_pipeline.prompts import generate_prompts
from style_pipeline.storage import expected_indices, prompt_is_complete, publish_bytes

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def png_bytes(color=(10, 20, 30)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (2, 2), color).save(buffer, format="PNG")
    return buffer.getvalue()


def write_png(path: Path, color=(1, 2, 3)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (2, 2), color).save(path)


class DeterminismTests(unittest.TestCase):
    def test_diversity_is_stable_across_hash_seeds(self):
        script = textwrap.dedent(
            """
            from style_pipeline.prompts import generate_prompts
            template = "A [a] and [b] with [c] under [d]."
            library = {slot: ["one", "two", "three"] for slot in ("a", "b", "c", "d")}
            prompts, strategy, _ = generate_prompts(
                template, library, 8, strategy="diversity", seed=11
            )
            assert strategy == "diversity"
            print("\\n".join(prompts))
            """
        )
        first = _run_prompt_script(script, "0")
        second = _run_prompt_script(script, "12345")
        self.assertEqual(first, second)
        self.assertEqual(len(first.splitlines()), 8)

    def test_different_seeds_diverge_and_uniqueness_is_bounded(self):
        template = "A [a] and [b] with [c] under [d]."
        library = {slot: ["one", "two"] for slot in ("a", "b", "c", "d")}
        seed_one, _, _ = generate_prompts(template, library, 8, strategy="diversity", seed=1)
        seed_two, _, _ = generate_prompts(template, library, 8, strategy="diversity", seed=2)
        self.assertNotEqual(seed_one, seed_two)

        overflow, _, _ = generate_prompts(template, library, 20, strategy="diversity", seed=4)
        self.assertEqual(len(overflow), 20)
        self.assertEqual(len(set(overflow)), 16)


class StorageTests(unittest.TestCase):
    def test_partial_and_corrupt_outputs_stay_incomplete(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            write_png(output / "prompt1_img0.png")
            self.assertFalse(prompt_is_complete(output, 1))
            self.assertEqual(
                pending_prompts([(1, "one")], output, None, False),
                [(1, "one")],
            )

            for index in range(1, 4):
                write_png(output / f"prompt1_img{index}.png", (index, 0, 0))
            (output / "prompt1_img0.png").write_bytes(b"not an image")
            kept = (output / "prompt1_img1.png").read_bytes()
            self.assertFalse(prompt_is_complete(output, 1))
            self.assertTrue(publish_bytes(output / "prompt1_img0.png", png_bytes()))
            self.assertEqual((output / "prompt1_img1.png").read_bytes(), kept)
            self.assertTrue(prompt_is_complete(output, 1))

    def test_manifest_cannot_excuse_a_corrupt_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            manifest = output / "manifest.jsonl"
            (output / "prompt3_img0.png").write_bytes(b"corrupt")
            append_jsonl(
                manifest,
                {
                    "kind": "generation",
                    "prompt_id": 3,
                    "status": "complete",
                    "output_indices": [0],
                },
            )
            self.assertFalse(prompt_is_complete(output, 3, manifest_path=manifest))
            write_png(output / "prompt3_img0.png")
            self.assertTrue(prompt_is_complete(output, 3, manifest_path=manifest))

    def test_failed_download_leaves_no_final_or_partial_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)

            def fetch(_number: int, _text: str) -> list[bytes]:
                raise RuntimeError("offline")

            code = run_image_batch(
                [(1, "a cup on a table")],
                output,
                fetch,
                backend="test",
                model="none",
                revision="none",
                attempts=2,
                pause=0,
            )
            self.assertEqual(code, 1)
            self.assertEqual(list(output.glob("*.png")), [])
            self.assertEqual(list(output.glob("*.part")), [])
            record = read_jsonl(output / "manifest.jsonl")[0]
            self.assertEqual(record["status"], "failed")
            self.assertNotIn("a cup on a table", (output / "manifest.jsonl").read_text(encoding="utf-8"))

    def test_retry_then_publish_without_replacing_valid_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            write_png(output / "prompt4_img0.png", (9, 9, 9))
            original = (output / "prompt4_img0.png").read_bytes()
            calls = {"count": 0}

            def fetch(_number: int, _text: str):
                calls["count"] += 1
                if calls["count"] < 3:
                    raise RuntimeError("try again")
                blobs = [png_bytes((index, index, index)) for index in range(1, 5)]
                return blobs, {"seed": 17, "prompt": "do not store this"}

            code = run_image_batch(
                [(4, "resume me")],
                output,
                fetch,
                backend="test",
                model="none",
                revision="none",
                attempts=3,
                pause=0,
            )
            self.assertEqual(code, 0)
            self.assertEqual(calls["count"], 3)
            self.assertEqual((output / "prompt4_img0.png").read_bytes(), original)
            self.assertTrue(prompt_is_complete(output, 4))
            record = read_jsonl(output / "manifest.jsonl")[-1]
            self.assertEqual(record["retries"], 2)
            self.assertEqual(record["seed"], 17)
            self.assertEqual(record["output_indices"], [0, 1, 2, 3])
            self.assertNotIn("prompt", record)
            manifest_text = (output / "manifest.jsonl").read_text(encoding="utf-8")
            self.assertNotIn("do not store this", manifest_text)
            self.assertEqual(record["prompt_sha256"], hashlib.sha256(b"resume me").hexdigest())

    def test_short_repair_keeps_the_previous_completion_contract(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            manifest = output / "manifest.jsonl"
            write_png(output / "prompt5_img0.png", (8, 8, 8))
            original = (output / "prompt5_img0.png").read_bytes()
            append_jsonl(
                manifest,
                {
                    "kind": "generation",
                    "prompt_id": 5,
                    "status": "complete",
                    "output_indices": [0, 1],
                },
            )

            def fetch(_number: int, _text: str) -> list[bytes]:
                return [png_bytes((1, 1, 1))]

            code = run_image_batch(
                [(5, "repair me")],
                output,
                fetch,
                backend="test",
                model="none",
                revision="none",
                attempts=1,
                pause=0,
                accept_short_response=True,
                manifest_path=manifest,
            )
            self.assertEqual(code, 1)
            self.assertEqual((output / "prompt5_img0.png").read_bytes(), original)
            self.assertFalse((output / "prompt5_img1.png").is_file())
            self.assertFalse(prompt_is_complete(output, 5, manifest_path=manifest))
            self.assertEqual(expected_indices(5, manifest, 4), [0, 1])
            records = read_jsonl(manifest)
            self.assertEqual(records[-1]["status"], "failed")
            self.assertEqual(records[-1]["output_indices"], [0, 1])
            complete = [record for record in records if record["status"] == "complete"]
            self.assertEqual(complete[-1]["output_indices"], [0, 1])

    def test_repair_completes_when_the_backend_fills_the_contract(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            manifest = output / "manifest.jsonl"
            write_png(output / "prompt6_img0.png", (4, 4, 4))
            original = (output / "prompt6_img0.png").read_bytes()
            append_jsonl(
                manifest,
                {
                    "kind": "generation",
                    "prompt_id": 6,
                    "status": "complete",
                    "output_indices": [0, 1],
                },
            )

            def fetch(_number: int, _text: str) -> list[bytes]:
                return [png_bytes((1, 1, 1)), png_bytes((2, 2, 2))]

            code = run_image_batch(
                [(6, "repair me")],
                output,
                fetch,
                backend="test",
                model="none",
                revision="none",
                attempts=1,
                pause=0,
                accept_short_response=True,
                manifest_path=manifest,
            )
            self.assertEqual(code, 0)
            self.assertEqual((output / "prompt6_img0.png").read_bytes(), original)
            self.assertTrue(prompt_is_complete(output, 6, manifest_path=manifest))
            self.assertEqual(expected_indices(6, manifest, 4), [0, 1])
            record = read_jsonl(manifest)[-1]
            self.assertEqual(record["status"], "complete")
            self.assertEqual(record["output_indices"], [0, 1])

    def test_manifest_refuses_credentials_and_secret_fields(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "manifest.jsonl"
            os.environ["STYLE_PIPELINE_TEST_TOKEN"] = "super-secret-value"
            try:
                with self.assertRaises(ValueError):
                    append_jsonl(path, {"kind": "generation", "note": "super-secret-value"})
                with self.assertRaises(ValueError):
                    append_jsonl(path, {"api_key": "not-written"})
            finally:
                os.environ.pop("STYLE_PIPELINE_TEST_TOKEN", None)
            self.assertFalse(path.exists())


class InferenceTests(unittest.TestCase):
    def test_precedence_trigger_and_filenames(self):
        row = {
            "default_inference_steps": "22",
            "default_guidance_scale": "8",
            "default_weight": "0.7",
            "default_trigger_word": "Token",
            "default_negative_prompt": "blur",
            "checkpointPath": "weights/example.safetensors",
        }
        args = argparse.Namespace(
            steps=None,
            guidance=None,
            weight=None,
            negative=None,
            width=1024,
            height=1024,
            seed=5,
            images_per_prompt=1,
        )
        job = plan_jobs({"studioStillv1": row}, [{"prompt_id": "001", "text": "a ceramic bowl"}], args)[0]
        self.assertEqual(job["steps"], 22)
        self.assertEqual(job["guidance"], 8)
        self.assertEqual(job["weight"], 0.7)
        self.assertEqual(job["negative_prompt"], "blur")
        self.assertEqual(job["prompt"], "a ceramic bowl, Token")

        args.steps = 10
        args.guidance = 4
        args.negative = "text"
        overridden = plan_jobs({"studioStillv1": row}, [{"prompt_id": "001", "text": "a token bowl"}], args)[0]
        self.assertEqual(overridden["steps"], 10)
        self.assertEqual(overridden["guidance"], 4)
        self.assertEqual(overridden["negative_prompt"], "text")
        self.assertEqual(overridden["prompt"], "a token bowl")

        empty = {"default_inference_steps": "", "default_guidance_scale": "unknown"}
        self.assertEqual(resolve_float(None, empty["default_inference_steps"], 30), 30)
        self.assertEqual(apply_trigger("Hello TOKEN", "token"), "Hello TOKEN")
        with self.assertRaises(ValueError):
            safe_filename_part("../escape", "styleName")
        with self.assertRaises(ValueError):
            safe_filename_part("a/b", "prompt_id")

    def test_mocked_runner_writes_a_manifest_without_loading_a_model(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            weights = folder / "weights" / "example.safetensors"
            weights.parent.mkdir()
            weights.write_bytes(b"not a real weight")
            registry = folder / "registry.csv"
            registry.write_text(
                "styleName,checkpointPath,default_weight,default_inference_steps,"
                "default_guidance_scale,default_trigger_word,default_negative_prompt\n"
                f"studioStillv1,{weights},0.7,22,8,Token,blur\n",
                encoding="utf-8",
            )
            prompts = folder / "prompts.jsonl"
            prompts.write_text('{"prompt_id": "001", "text": "a ceramic bowl"}\n', encoding="utf-8")
            parser = argparse.ArgumentParser()
            configure_infer(parser)
            args = parser.parse_args(
                [
                    "--registry",
                    str(registry),
                    "--prompts",
                    str(prompts),
                    "--out",
                    str(folder / "outputs"),
                    "--styles",
                    "studioStillv1",
                    "--seed",
                    "5",
                    "--device",
                    "cpu",
                    "--cache-dir",
                    str(folder / "cache"),
                ]
            )
            self.assertIsNone(args.steps)
            code = infer_run(args, runner_factory=_FakeRunner)
            self.assertEqual(code, 0)
            images = list((folder / "outputs").glob("*.png"))
            self.assertEqual(len(images), 1)
            self.assertEqual(list((folder / "outputs").glob("*.part")), [])
            record = read_jsonl(folder / "outputs" / "manifest.jsonl")[0]
            self.assertEqual(record["status"], "complete")
            self.assertEqual(record["seed"], 5)
            self.assertEqual(record["steps"], 22)
            self.assertEqual(record["guidance"], 8)
            self.assertEqual(record["lora_weight"], 0.7)
            self.assertEqual(record["revision"], "unspecified")
            self.assertTrue(record["checkpoint_sha256"])
            self.assertNotIn("a ceramic bowl", (folder / "outputs" / "manifest.jsonl").read_text(encoding="utf-8"))


class DatasetTests(unittest.TestCase):
    def test_unmatched_images_are_fatal_unless_allowed(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            images = folder / "trainImages"
            images.mkdir()
            (images / "prompt1_img0.png").write_bytes(b"png")
            (images / "orphan.png").write_bytes(b"png")
            prompts = folder / "prompts.txt"
            write_numbered_prompts(prompts, ["first caption"])
            with self.assertRaises(DatasetError):
                build_metadata(images, prompts, "captions", None)
            rows = build_metadata(images, prompts, "captions", None, allow_missing=True)
            self.assertEqual(rows, [{"file_name": "prompt1_img0.png", "text": "first caption"}])

            args = argparse.Namespace(
                style_dir=None,
                images=images,
                prompts=prompts,
                mode="trigger_token_only",
                trigger="demo_v1",
                allow_missing=True,
                out=None,
            )
            self.assertEqual(annotate_run(args), 0)
            metadata = (images / "metadata.jsonl").read_text(encoding="utf-8")
            self.assertIn("demo_v1", metadata)
            self.assertFalse((folder / "metadata.jsonl").exists())

    def test_checker_reports_structure_without_caption_text(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            (folder / "StyleTemplate.txt").write_text("A [object].\n", encoding="utf-8")
            (folder / "referenceLibrary.json").write_text(
                '{"object": [{"id": "object_001", "text": "hidden option"},'
                ' {"id": "object_001", "text": "other hidden option"}]}',
                encoding="utf-8",
            )
            (folder / "prompts.txt").write_text("this line is not numbered\n", encoding="utf-8")
            images = folder / "trainImages"
            images.mkdir()
            (images / "prompt1_img0.png").write_bytes(b"corrupt")
            (images / "metadata.jsonl").write_text("{not json}\n", encoding="utf-8")
            report = inspect_style(folder)
            joined = "\n".join(report["problems"])
            self.assertNotIn("hidden option", joined)
            self.assertIn("duplicate library id object_001", joined)
            self.assertIn("not a readable image", joined)
            self.assertIn("not valid JSON", joined)

    def test_metadata_must_match_images_one_to_one(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            (folder / "StyleTemplate.txt").write_text("A [object].\n", encoding="utf-8")
            (folder / "referenceLibrary.json").write_text(
                '{"object": [{"id": "object_001", "text": "cup"}]}',
                encoding="utf-8",
            )
            (folder / "prompts.txt").write_text("1. a cup\n", encoding="utf-8")
            images = folder / "trainImages"
            images.mkdir()
            write_png(images / "prompt1_img0.png")
            (images / "metadata.jsonl").write_text(
                '{"file_name": "prompt1_img0.png", "text": ""}\n'
                '{"file_name": "prompt1_img0.png", "text": "caption"}\n'
                '{"file_name": "missing.png", "text": "caption"}\n',
                encoding="utf-8",
            )
            report = inspect_style(folder)
            joined = "\n".join(report["problems"])
            self.assertNotIn("a cup", joined)
            self.assertIn("empty caption", joined)
            self.assertIn("metadata repeats prompt1_img0.png", joined)
            self.assertIn("metadata names missing image missing.png", joined)


class _FakeRunner:
    def __init__(self, _base_model, _cache_dir, _device, _styles, revision=None):
        self.revision = revision

    def generate(self, _job):
        return argparse.Namespace(images=[Image.new("RGB", (4, 4), (3, 4, 5))])


def _run_prompt_script(script: str, hash_seed: str) -> str:
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = hash_seed
    env["PYTHONPATH"] = str(SRC)
    result = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        cwd=ROOT,
    )
    if result.returncode != 0:
        raise AssertionError(result.stderr)
    return result.stdout
