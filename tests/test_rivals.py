"""Synthetic release fixtures only. No game installation or engine is needed."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from arena import rivals


class RivalProfiles(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "Game"
        self.folder = Path(temp.name) / "Worker"
        self.folder.mkdir()

    def fixture(self, name="dantes_eden-mix.def"):
        spec = rivals._SOURCES[name.lower()]
        folder = self.root / "chars/角色 With Spaces"
        folder.mkdir(parents=True, exist_ok=True)
        self.source = folder / name
        self.config = folder / spec.config
        self.path = self.source.relative_to(self.root).as_posix()
        self.media = folder / "media/assets.sff"
        self.media.parent.mkdir(exist_ok=True)
        self.media.write_bytes(b"asset")
        (folder / "Movelist.dat").write_bytes(b"commands")
        cfg = [b";"] * 85
        if spec.slot == "st8":
            cfg[40] = b"trigger6= ( 1 );" + "補正".encode("cp932")
            cfg[60] = b"trigger12=0&&var(41):= ( 0 )"
            cfg[64] = b"trigger14=0&&var(41):= ( 0 )"
            cfg[68] = b"trigger16=0&&var(41):= ( 0 )"
            cfg[83] = b"trigger20=0&&var(21):= ( 0 )"
        else:
            cfg[12] = b"var(59) = 0  ;" + "开关".encode("gbk")
        self.original = b"\r\n".join(cfg)
        self.config.write_bytes(self.original)
        files = ["[Info]", "name = Demo", "[Files]", f"{spec.slot} = {spec.config}",
                 "sprite = media/assets.sff ; asset", ";pal12 = ignored.act"]
        if spec.slot == "st7":
            files.append("movelist = movelist.dat")
        for color in (7, 10, 11, 12):
            files.append(f"pal{color} = color.act")
        (folder / "color.act").write_bytes(b"color")
        self.raw = "\r\n".join(files).encode()
        self.source.write_bytes(self.raw)
        # Register this synthetic release in place of the local proprietary files.
        known = replace(spec, definition_sha=sha256(self.raw).hexdigest(),
                        config_sha=sha256(self.original).hexdigest())
        override = patch.dict(rivals._SOURCES, {name.lower(): known})
        override.start()
        self.addCleanup(override.stop)

    def prepare(self, profile, color):
        path, info = rivals.prepare_rival(self.root, self.folder, self.path, profile, color)
        self.assertEqual(self.source.read_bytes(), self.raw)
        self.assertEqual(self.config.read_bytes(), self.original)
        self.assertEqual(json.loads(json.dumps(info)), info)
        target = Path(path)
        self.assertTrue(target.is_absolute())
        self.assertTrue(target.is_relative_to(self.folder.resolve()))
        self.assertIn("sprite = chars/角色 With Spaces/media/assets.sff ; asset", target.read_text(encoding="utf8"))
        self.assertEqual(len(list(target.parent.iterdir())), 2)
        cfg = (target.parent / self.config.name).read_bytes()
        self.assertEqual(sha256(cfg).hexdigest(), info["prepared_config_sha256"])
        self.assertEqual(sha256(target.read_bytes()).hexdigest(), info["prepared_def_sha256"])
        return cfg, info

    def test_stock_and_bad_parameters(self):
        self.assertEqual(rivals.prepare_rival(self.root, self.folder, "any.def", "stock", 1),
                         ("any.def", {}))
        self.fixture()
        for profile, color in [("dantes-top", 9), ("dantes-top", 12), ("dantes-challenge", 10),
                               ("nanaya", 7), ("typo", 7), ("nanaya", 13), ("dantes-top", 10.)]:
            with self.subTest(profile=profile, color=color), self.assertRaises(ValueError):
                rivals.prepare_rival(self.root, self.folder, self.path, profile, color)
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_author_top_only_four_switches(self):
        self.fixture()
        cfg, info = self.prepare("dantes-top", 11)
        expected = self.original.replace(b"trigger6= ( 1 )", b"trigger6= ( 0 )")
        expected = expected.replace(b"trigger12=0&&var(41):= ( 0 )", b"trigger12=0&&var(41):= ( 2 )")
        expected = expected.replace(b"trigger16=0&&var(41):= ( 0 )", b"trigger16=0&&var(41):= ( 1 )")
        expected = expected.replace(b"var(21):= ( 0 )", b"var(21):= ( 10 )")
        self.assertEqual(cfg, expected)
        self.assertEqual({c["line"] for c in info["changes"].values()}, {41, 61, 69, 84})

    def test_color_12_preserves_autoconfig(self):
        self.fixture()
        cfg, info = self.prepare("dantes-challenge", 12)
        self.assertEqual(cfg, self.original)
        self.assertEqual(info["changes"], {})

    def test_nanaya_only_enable_ai(self):
        self.fixture("SU-Shiki 1.1.def")
        cfg, _ = self.prepare("nanaya", 7)
        self.assertEqual(cfg, self.original.replace(b"var(59) = 0", b"var(59) = 1"))

    def test_changed_inputs_or_missing_media_fail(self):
        self.fixture()
        for p in (self.config, self.source):
            raw = p.read_bytes()
            p.write_bytes(raw + b" ")
            with self.assertRaises(ValueError):
                self.prepare("dantes-top", 10)
            p.write_bytes(raw)
        self.media.rename(self.media.with_suffix(".moved"))
        with self.assertRaises(ValueError):
            self.prepare("dantes-top", 10)
        self.assertEqual(list(self.folder.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
