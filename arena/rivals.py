"""Prepare the character author's AI settings in a private Quick VS directory."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re


@dataclass(frozen=True)
class _Source:
    slot: str
    config: str
    definition_sha: str
    config_sha: str


# These profiles depend on specific local releases. A different config must be
# reviewed before applying switches, including those we expect to stay unchanged.
_SOURCES = {
    "dantes_eden-mix.def": _Source(
        "st8", "config.txt",
        "7d1a181d76431d016dd2cb892f744e76e7e313e9967918d4d6dcabf861278bc0",
        "ba727c05a9867bb480fdcf0d8be3c49c2bd9f7f9354aeb46fe1a964e64c2688b"),
    "su-shiki 1.1.def": _Source(
        "st7", "SU-Shiki-2.cns",
        "dad76be74890484e1ba5586eda52c2037d50e9536bd2e2e24da36320952783aa",
        "5f6c1499b6fbfe04c4e5e3568afd882817e8f161d71c31d10827f6eb23aba9ca"),
    "thunder-akatsuki 1.1.def": _Source(
        "st7", "Thunder-Akatsuki-2.cns",
        "658466469061549f5606dd01bf8f591d0bd6d3c4bf86ec5fa1022e168f257390",
        "98e03e40c7738c6b007feffb43b3ef4c4c41296dcc062a81f0b433ab01a14631"),
}

# Match only the specified assignment, before its comment. Byte substitutions
# preserve the original CP932/GBK text, including line endings.
_SWITCHES = {
    "dantes-top": (
        ("combo_scaling", 41, rb"trigger6\s*=\s*\(\s*(1)\s*\)", 0),
        ("awakening", 61, rb"trigger12=0&&var\(41\):=\s*\(\s*(0)\s*\)", 2),
        ("performance", 69, rb"trigger16=0&&var\(41\):=\s*\(\s*(0)\s*\)", 1),
        ("power_gain", 84, rb"trigger20=0&&var\(21\):=\s*\(\s*(0)\s*\)", 10),
    ),
    "dantes-challenge": (),  # Color 12 applies its own settings.
    "nanaya": (("author_ai", 13, rb"var\(59\)\s*=\s*(0)", 1),),
}
_COLORS = {"dantes-top": (10, 11), "dantes-challenge": (12,), "nanaya": range(1, 13)}


def _patch(raw, profile):
    lines = raw.splitlines(keepends=True)
    changes = {}
    for key, number, pattern, value in _SWITCHES[profile]:
        line = lines[number - 1]
        m = re.fullmatch(pattern, line.partition(b";")[0].rstrip())
        if not m:
            raise ValueError(f"{profile}: unexpected {key} setting on line {number}")
        lines[number - 1] = line[:m.start(1)] + str(value).encode("ascii") + line[m.end(1):]
        changes[key] = {"line": number, "before": int(m[1]), "after": value}
    return b"".join(lines), changes


def _redirect(root, source, spec, definition, color):
    # Ikemen searches the .def directory and then the game's working directory.
    # Keep only the config next to the private .def. No media copies or symlinks.
    inside = False
    seen = set()
    output = []
    for line in definition.decode("utf-8").splitlines(keepends=True):
        active = line.partition(";")[0].strip()
        if active.startswith("["):
            inside = active.lower() == "[files]"
        elif inside and "=" in active:
            key, ref = (s.strip() for s in active.split("=", 1))
            key = key.lower()
            if key in seen:
                raise ValueError(f"duplicate character file: {key}")
            seen.add(key)
            if key == spec.slot:
                if ref != spec.config:
                    raise ValueError(f"unexpected {key} config: {ref}")
            else:
                file = (source.parent / ref.replace("\\", "/")).resolve()
                # Both Nanaya releases list "movelist.dat" but ship "Movelist.dat".
                if key == "movelist" and spec.slot == "st7":
                    file = (source.parent / "Movelist.dat").resolve()
                if not file.is_relative_to(source.parent) or not file.is_file():
                    raise ValueError(f"missing or external character asset: {ref}")
                rel = file.relative_to(root).as_posix()
                # Substitute the value field only, preserving the .def comments.
                pos = line.index(ref, line.index("=") + 1)
                line = line[:pos] + rel + line[pos + len(ref):]
        output.append(line)
    if not {spec.slot, f"pal{color}"} <= seen:
        raise ValueError(f"missing {spec.slot} or palette {color} in {source.name}")
    return "".join(output).encode("utf-8")


def prepare_rival(root: Path, folder: Path, path: str, profile: str, color: int) -> tuple[str, dict]:
    """Return the Quick VS path and stable audit fields for one opponent."""
    if profile == "stock":
        return path, {}
    if profile not in _COLORS or type(color) is not int or color not in _COLORS[profile]:
        raise ValueError(f"invalid rival profile or palette: {profile}, {color}")
    root = root.resolve()
    source = (root / path).resolve(strict=True)
    spec = _SOURCES.get(source.name.lower())
    if (not source.is_relative_to(root / "chars") or spec is None
            or (spec.slot == "st7") != (profile == "nanaya")):
        raise ValueError(f"{path} does not support profile {profile}")
    definition = source.read_bytes()
    raw = (source.parent / spec.config).read_bytes()
    if sha256(definition).hexdigest() != spec.definition_sha or sha256(raw).hexdigest() != spec.config_sha:
        raise ValueError(f"{profile}: unrecognized release or changed switches in {source.name} / {spec.config}")
    modified, changes = _patch(raw, profile)
    redirected = _redirect(root, source, spec, definition, color)
    dest = folder.resolve(strict=True) / "rival"
    dest.mkdir(exist_ok=False)
    (dest / spec.config).write_bytes(modified)
    target = dest / source.name
    target.write_bytes(redirected)
    return target.as_posix(), {
        "profile": profile, "color": color, "source": source.relative_to(root).as_posix(),
        "config": spec.config, "changes": changes,
        "source_def_sha256": spec.definition_sha, "prepared_def_sha256": sha256(redirected).hexdigest(),
        "source_config_sha256": spec.config_sha, "prepared_config_sha256": sha256(modified).hexdigest(),
    }
