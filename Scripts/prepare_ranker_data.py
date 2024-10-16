"""Cache the pinned C snapshots and, optionally, the CodeBERT starting checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".ranker-cache"
REVISIONS = {
    "wireshark": "8c811459b3eaaa76f769fbeef93f252c1125dea6",
    "coreutils": "2a809125299261db9db9b97e93b5885223c6e9d3",
}
BASE = "https://huggingface.co/microsoft/codebert-base-mlm/resolve/71b41964e82666ecdb8c72b11d8a02395e6fcda5"
BASE_DIGEST = "8e0030964e927c515a7a0ff3e6964339de1c2b08bcf28f655e96571c7069cab8"


def download(url, destination, digest=None):
    if not destination.exists():
        with urlopen(url, timeout=120) as source, NamedTemporaryFile(
                dir=destination.parent, delete=False) as temp:
            shutil.copyfileobj(source, temp)
        Path(temp.name).replace(destination)
    if digest:
        with destination.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"unexpected SHA-256 for {destination}")


def snapshot(project, revision):
    name = f"{project}-{revision}"
    directory = CACHE / name
    if directory.is_dir():
        return directory
    archive = CACHE / f"{name}.tar.gz"
    download(f"https://codeload.github.com/{project}/{project}/tar.gz/{revision}", archive)
    database = ROOT / "rete-feature-extracter/wireshark_compile_commands.json"
    files = {Path(row["file"]).relative_to("/rete/wireshark")
             for row in json.loads(database.read_text()) if row["file"].endswith(".c")}
    with TemporaryDirectory(dir=CACHE) as temporary, tarfile.open(archive, "r:gz") as source:
        extracted = Path(temporary) / name
        for member in source:
            if not member.isfile() or not member.name.endswith(".c"):
                continue
            relative = Path(member.name).relative_to(name)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"invalid archive path {member.name}")
            if project == "wireshark" and relative not in files:
                continue
            if project == "coreutils" and relative.parts[0] != "src":
                continue
            target = extracted / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.extractfile(member) as data, target.open("wb") as stream:
                shutil.copyfileobj(data, stream)
        extracted.rename(directory)
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pretrained", action="store_true", help="also cache the original CodeBERT model")
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True)
    for project, revision in REVISIONS.items():
        print(snapshot(project, revision))
    if args.pretrained:
        model = CACHE / "codebert-base-mlm"
        model.mkdir(exist_ok=True)
        for filename in ("config.json", "vocab.json", "merges.txt", "tokenizer_config.json",
                         "special_tokens_map.json", "pytorch_model.bin"):
            digest = BASE_DIGEST if filename == "pytorch_model.bin" else None
            download(f"{BASE}/{filename}", model / filename, digest)
        print(model)


if __name__ == "__main__":
    main()
