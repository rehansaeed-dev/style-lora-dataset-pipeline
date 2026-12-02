import json
import tempfile
import unittest
from pathlib import Path

from style_pipeline.annotate import build_metadata
from style_pipeline.check_style import inspect_style
from style_pipeline.infer import load_prompt_file, load_registry
from style_pipeline.io_utils import pending_prompts, write_numbered_prompts
from style_pipeline.library import build_from_sheet, load_library
from style_pipeline.midjourney import main as midjourney_main
from style_pipeline.prompts import generate_prompts

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "examples" / "demo_style"


class PromptTests(unittest.TestCase):
    def test_coverage_uses_every_option_evenly(self):
        template = (DEMO / "StyleTemplate.txt").read_text(encoding="utf-8")
        library = load_library(DEMO / "referenceLibrary.json")
        first, strategy, combinations = generate_prompts(template, library, 9, seed=7)
        second, _, _ = generate_prompts(template, library, 9, seed=7)

        self.assertEqual(strategy, "coverage")
        self.assertEqual(first, second)
        self.assertEqual(len(first), 9)
        self.assertFalse(any("[" in prompt for prompt in first))
        for slot, options in library.items():
            used = [combination[slot] for combination in combinations]
            self.assertEqual(sorted(used), sorted(options * 3))

    def test_diversity_returns_the_requested_count(self):
        template = "A [a] and [b] with [c] under [d]."
        library = {slot: ["one", "two"] for slot in ("a", "b", "c", "d")}
        prompts, strategy, combinations = generate_prompts(template, library, 5, seed=3)
        self.assertEqual(strategy, "diversity")
        self.assertEqual(len(prompts), 5)
        self.assertEqual(len(combinations), 5)

    def test_missing_slot_is_an_error(self):
        with self.assertRaises(ValueError):
            generate_prompts("A [object] on [missing].", {"object": ["cup"]}, 2, seed=1)


class LibraryTests(unittest.TestCase):
    def test_csv_becomes_id_text_entries(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "referenceLibrary.json"
            library = build_from_sheet(ROOT / "examples" / "library.example.csv", destination)
            loaded = load_library(destination)
            self.assertEqual(loaded["object"][0], "a red ceramic mug")
            self.assertEqual(library["surface"][1]["id"], "surface_002")


class AnnotateTests(unittest.TestCase):
    def test_caption_modes(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            images = folder / "trainImages"
            images.mkdir()
            (images / "prompt1_img0.png").write_bytes(b"png")
            (images / "prompt2_img1.png").write_bytes(b"png")
            (images / "notes.txt").write_text("ignore", encoding="utf-8")
            prompts = folder / "prompts.txt"
            write_numbered_prompts(prompts, ["first caption", "second caption"])

            trigger_only = build_metadata(images, prompts, "trigger_token_only", "demo_v1")
            self.assertEqual(trigger_only[0]["text"], "demo_v1")
            self.assertEqual([row["file_name"] for row in trigger_only], ["prompt1_img0.png", "prompt2_img1.png"])

            captions = build_metadata(images, prompts, "captions", None)
            self.assertEqual(captions[1]["text"], "second caption")

            both = build_metadata(images, prompts, "trigger_token_caption", "demo_v1")
            self.assertEqual(both[0]["text"], "demo_v1, first caption")


class CheckTests(unittest.TestCase):
    def test_demo_style_has_template_and_library(self):
        report = inspect_style(DEMO)
        names = [slot["name"] for slot in report["slots"]]
        self.assertEqual(names, ["object", "surface", "lighting"])
        self.assertEqual(report["problems"], [])
        self.assertEqual(report["counts"]["prompts"], 9)


class JobTests(unittest.TestCase):
    def test_resume_skips_only_a_complete_prompt(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            for index in range(4):
                Image.new("RGB", (2, 2), (index, 0, 0)).save(output / f"prompt1_img{index}.png")
            pending = pending_prompts([(1, "one"), (2, "two")], output, limit=None, overwrite=False)
            self.assertEqual(pending, [(2, "two")])

    def test_midjourney_dry_run_does_not_need_credentials(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            prompts = folder / "prompts.txt"
            write_numbered_prompts(prompts, ["a cup on a table"])
            code = midjourney_main(
                ["--prompts", str(prompts), "--out", str(folder / "raw"), "--dry-run", "--limit", "1"]
            )
            self.assertEqual(code, 0)
            self.assertFalse((folder / "raw").exists())


class InferenceConfigTests(unittest.TestCase):
    def test_registry_and_prompt_file_parse(self):
        registry = load_registry(ROOT / "examples" / "lora_registry.example.csv", ["studioStillv1"])
        self.assertEqual(registry["studioStillv1"]["default_trigger_word"], "studioStill_v1.0")
        self.assertTrue(registry["studioStillv1"]["checkpointPath"].endswith("studioStillv1.safetensors"))

        prompts = load_prompt_file(ROOT / "examples" / "prompts_test.example.jsonl")
        self.assertEqual(prompts[0]["prompt_id"], "001")
        json.dumps(prompts)


if __name__ == "__main__":
    unittest.main()
