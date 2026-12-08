from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from evaluation import __main__ as evaluation_cli
from evaluation.backends import AudioScorers
from evaluation.runner import evaluate
from model_clients import __main__ as client_cli
from model_clients.archive import archive_render
from model_clients.chat import ModelResponse, build_request
from utils.manifest import load_manifest
from utils.run_archive import RunArchive, case_id

MANIFESTS = Path(__file__).resolve().parents[1] / "manifests"


class GenerationArchiveTests(unittest.TestCase):
    def test_six_manifests_generate_requests_and_distinct_folders(self):
        paths = set()
        for path in sorted(MANIFESTS.glob("*.jsonl")):
            cases = load_manifest(path, [path.stem])
            self.assertEqual(len(cases), 50)
            for case in cases:
                build_request(case, "endpoint")
                folder = RunArchive(Path("runs"), "model", "griffin-lim").folder(case)
                self.assertEqual(folder.parent.parent.name, path.stem)
                self.assertRegex(folder.name, r"^(private|public)#[A-Za-z0-9_-]+#[0-9]{3}$")
                paths.add(folder)
        self.assertEqual(len(paths), 300)

    def test_tta_id_survives_slicing_and_reordering(self):
        raw = (MANIFESTS / "tta.jsonl").read_text().splitlines()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.jsonl"
            path.write_text(raw[-1] + "\n" + raw[0] + "\n")
            rows = load_manifest(path)
            self.assertEqual([case_id(r) for r in rows], ["private#sound#010", "public#sound#001"])

    def test_generate_render_resume_and_evaluate_using_both_cli_entry_points(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            manifest = str(MANIFESTS / "basic_tts.jsonl")
            selection = ["--case-id", "public#en#001", "--runs-root", tmp]
            args = ["client", "run", manifest, "--model", "org/model", "--model-name", "demo", *selection]
            source = "def draw():\n    return np.full((513, 200), -60.0)\n"
            response = ModelResponse(source, "org/model", "request-id", {}, "stop")
            with redirect_stdout(io.StringIO()), patch("sys.argv", args), \
                    patch.object(client_cli.ChatClient, "complete", return_value=response) as endpoint:
                client_cli.main()
                client_cli.main()
                endpoint.assert_called_once()
            folder = base / "demo/basic_tts/griffin-lim/public#en#001"
            self.assertEqual((folder / "drawing.py").read_text(), source)
            self.assertGreater(sf.info(folder / "audio.wav").frames, 0)
            report = base / "report.json"
            args = ["evaluate", manifest, "--model", "demo", "--out", str(report), *selection]
            with redirect_stdout(io.StringIO()), patch("sys.argv", args), \
                    patch("evaluation.tts.scoring.score", return_value={"score": 83, "language": "en",
                          "protocol": "test"}) as score:
                evaluation_cli.main()
            self.assertEqual(score.call_args.args[1], folder / "audio.wav")
            row = json.loads(report.read_text())["tasks"]["tts"]["cases"][0]
            self.assertEqual((row["case_id"], row["score"]), ("public#en#001", 83))

    def test_native_import_is_idempotent_and_checks_render_and_source(self):
        case = load_manifest(MANIFESTS / "score_to_instrument.jsonl", selected_case="public#mono#001")[0]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = RunArchive(root, "model", "midi")
            code, wav = root / "music.py", root / "music.wav"
            code.write_text("# MIDI source\n")
            sf.write(wav, np.zeros(1600), 16000)
            folder = archive_render(archive, case, code, wav)
            self.assertEqual(folder, root / "model/score_to_instrument/midi/public#mono#001")
            self.assertEqual(archive_render(archive, case, code, wav), folder)
            other = RunArchive(root, "model", "griffin-lim")
            result = evaluate([case], root, root, archive=other)["tasks"][case["task"]]
            self.assertEqual(result["pending"][0]["status"], "missing")
            with patch("evaluation.generation.score_to_instrument.score",
                       return_value={"group": "mono", "score": 75}) as score:
                evaluate([case], root, root, AudioScorers(), archive=archive)
                self.assertEqual(score.call_args.args[1], folder / "audio.wav")
            code.write_text("# different")
            with self.assertRaisesRegex(ValueError, "different candidate"):
                archive_render(archive, case, code, wav)
            (folder / "drawing.py").write_text("# edited")
            with self.assertRaisesRegex(ValueError, "source checksum mismatch"):
                evaluate([case], root, root, archive=archive)
