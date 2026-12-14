r"""Rebuild xception_model.pt from the multi-volume RAR5 archive in model_parts/.

    python scripts\reconstruct_checkpoint.py                     # model_parts\ -> models\xception_model.pt
    python scripts\reconstruct_checkpoint.py <folder-or-part01.rar> <output.pt>
    python scripts\reconstruct_checkpoint.py --list              # check the volumes only, write nothing

WHY A SCRIPT: the volumes are a real RAR5 multi-volume archive. Every volume
has its own headers, so simply joining the files together (copy /b) does NOT
give the original file. WinRAR or 7-Zip open part01 and extract it correctly;
this script does the same job with the Python standard library alone, so a
machine without those tools can rebuild the checkpoint.

SCOPE: only archives written with the "Store" method (no compression) are
supported, which is how xception_model_10mb.part*.rar was made (each volume's
header says method 0). A compressed or encrypted archive is refused with a
clear message rather than guessed at.

CHECKS PERFORMED
  * every expected volume exists, numbered without gaps or duplicates;
  * each volume starts with the RAR5 signature and every block header passes
    its CRC32;
  * volume numbers inside the archive match the order of the files;
  * the last volume says "no more volumes";
  * each split piece of the data passes its CRC32, and the rebuilt file's size
    and whole-file CRC32 equal the values stored in the archive;
  * if the result is a ZIP container (PyTorch checkpoints are), every entry's
    own CRC32 is verified as well.

SAFETY: the file is written to "<output>.partial" and renamed only after all
checks pass. An existing output file is never overwritten unless it is
identical (nothing to do) or --replace is given, in which case the old file
is kept next to it under a new name; nothing is deleted.
"""

import argparse
import hashlib
import json
import re
import struct
import sys
import zipfile
import zlib
from pathlib import Path

RAR5_SIGNATURE = b"Rar!\x1a\x07\x01\x00"

BLOCK_MAIN, BLOCK_FILE, BLOCK_SERVICE, BLOCK_ENCRYPTION, BLOCK_END = 1, 2, 3, 4, 5

HFL_EXTRA, HFL_DATA, HFL_FROM_PREVIOUS, HFL_TO_NEXT = 0x1, 0x2, 0x8, 0x10
MAIN_VOLUME, MAIN_VOLUME_NUMBER = 0x1, 0x2
FILE_DIRECTORY, FILE_MTIME, FILE_CRC = 0x1, 0x2, 0x4
END_MORE_VOLUMES = 0x1
EXTRA_FILE_ENCRYPTION = 0x01

CHUNK = 1 << 20
VOLUME_NAME = re.compile(r"^(?P<stem>.+)\.part(?P<number>\d+)\.rar$", re.IGNORECASE)


class RarError(Exception):
    """The archive is damaged, incomplete or of an unsupported kind."""


# --------------------------------------------------------------- parsing --
def _read_vint(stream):
    """Read a RAR5 variable-length integer; return (value, raw_bytes)."""
    value, shift, raw = 0, 0, b""
    while True:
        byte = stream.read(1)
        if not byte:
            raise RarError("unexpected end of file inside a header")
        raw += byte
        value |= (byte[0] & 0x7F) << shift
        if not byte[0] & 0x80:
            return value, raw
        shift += 7
        if shift > 63:
            raise RarError("malformed variable-length integer")


def _vint_at(buffer, pos):
    value, shift = 0, 0
    while True:
        if pos >= len(buffer):
            raise RarError("header is shorter than its own size field says")
        byte = buffer[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, pos
        shift += 7


class Block:
    """One parsed block header (data area is located, not read)."""

    def __init__(self, kind, flags, data_offset, data_size):
        self.kind, self.flags = kind, flags
        self.data_offset, self.data_size = data_offset, data_size
        self.archive_flags = 0
        self.volume_number = None
        self.end_flags = 0
        self.name = None
        self.unpacked_size = None
        self.crc32 = None
        self.method = None
        self.is_directory = False
        self.encrypted = False


def parse_volume(path):
    """Parse every block of one volume, verifying each header's CRC32."""
    blocks = []
    with open(path, "rb") as stream:
        if stream.read(8) != RAR5_SIGNATURE:
            raise RarError(f"{Path(path).name}: not a RAR5 volume (signature missing)")
        while True:
            crc_bytes = stream.read(4)
            if not crc_bytes:
                break
            if len(crc_bytes) < 4:
                raise RarError(f"{Path(path).name}: truncated block header")
            expected_crc = struct.unpack("<I", crc_bytes)[0]
            size, size_raw = _read_vint(stream)
            body = stream.read(size)
            if len(body) != size:
                raise RarError(f"{Path(path).name}: file ends inside a block header (truncated?)")
            if zlib.crc32(size_raw + body) != expected_crc:
                raise RarError(f"{Path(path).name}: a block header failed its CRC32 check (damaged)")

            kind, pos = _vint_at(body, 0)
            flags, pos = _vint_at(body, pos)
            extra_size = data_size = 0
            if flags & HFL_EXTRA:
                extra_size, pos = _vint_at(body, pos)
            if flags & HFL_DATA:
                data_size, pos = _vint_at(body, pos)
            block = Block(kind, flags, stream.tell(), data_size)

            if kind == BLOCK_MAIN:
                block.archive_flags, pos = _vint_at(body, pos)
                if block.archive_flags & MAIN_VOLUME_NUMBER:
                    block.volume_number, pos = _vint_at(body, pos)
                elif block.archive_flags & MAIN_VOLUME:
                    block.volume_number = 0
            elif kind == BLOCK_FILE:
                file_flags, pos = _vint_at(body, pos)
                block.is_directory = bool(file_flags & FILE_DIRECTORY)
                block.unpacked_size, pos = _vint_at(body, pos)
                _attributes, pos = _vint_at(body, pos)
                if file_flags & FILE_MTIME:
                    pos += 4
                if file_flags & FILE_CRC:
                    block.crc32 = struct.unpack_from("<I", body, pos)[0]
                    pos += 4
                compression, pos = _vint_at(body, pos)
                block.method = (compression >> 7) & 0x7
                _host_os, pos = _vint_at(body, pos)
                name_length, pos = _vint_at(body, pos)
                block.name = body[pos:pos + name_length].decode("utf-8", "replace")
                pos += name_length
                extra_end = len(body)
                extra_pos = extra_end - extra_size
                while extra_size and extra_pos < extra_end:
                    record_size, p = _vint_at(body, extra_pos)
                    record_type, _ = _vint_at(body, p)
                    if record_type == EXTRA_FILE_ENCRYPTION:
                        block.encrypted = True
                    extra_pos = p + record_size
            elif kind == BLOCK_ENCRYPTION:
                block.encrypted = True
            elif kind == BLOCK_END:
                block.end_flags, pos = _vint_at(body, pos)

            blocks.append(block)
            stream.seek(block.data_offset + block.data_size)
            if kind == BLOCK_END:
                break
    return blocks


# ------------------------------------------------------------- volumes --
def discover_volumes(source):
    """Return the ordered list of volume paths for ``source`` (folder or first volume)."""
    source = Path(source)
    if source.is_file():
        match = VOLUME_NAME.match(source.name)
        if not match:
            raise RarError(f"{source.name} does not look like '<name>.partNN.rar'")
        folder, only_stem = source.parent, match.group("stem")
    elif source.is_dir():
        folder, only_stem = source, None
    else:
        raise RarError(f"{source} does not exist")

    groups = {}
    for entry in folder.iterdir():
        match = VOLUME_NAME.match(entry.name)
        if match and entry.is_file():
            groups.setdefault(match.group("stem"), {}).setdefault(
                int(match.group("number")), []).append(entry)
    if only_stem is not None:
        groups = {only_stem: groups.get(only_stem, {})}
    groups = {k: v for k, v in groups.items() if v}
    if not groups:
        raise RarError(f"no '*.partNN.rar' volumes found in {folder}")
    if len(groups) > 1:
        raise RarError(
            f"several archives found ({', '.join(sorted(groups))}); pass the first volume of the one you want"
        )
    stem, numbered = next(iter(groups.items()))

    duplicated = sorted(n for n, files in numbered.items() if len(files) > 1)
    if duplicated:
        raise RarError(f"duplicate volume number(s): {duplicated}")
    last = max(numbered)
    missing = [n for n in range(1, last + 1) if n not in numbered]
    if missing:
        raise RarError(f"missing volume(s): {missing} (found {len(numbered)} of at least {last})")
    if min(numbered) != 1:
        raise RarError("the archive must start at part 1")
    return [numbered[n][0] for n in range(1, last + 1)]


def inspect_archive(volumes):
    """Parse all volumes and check that they form one complete, extractable archive.

    Returns the list of per-volume file pieces for the single stored member.
    """
    pieces, member = [], None
    for index, path in enumerate(volumes):
        blocks = parse_volume(path)
        if not blocks or blocks[0].kind != BLOCK_MAIN:
            raise RarError(f"{path.name}: no archive header found")
        main, end = blocks[0], blocks[-1]
        if len(volumes) > 1 and not main.archive_flags & MAIN_VOLUME:
            raise RarError(f"{path.name}: is not marked as a volume of a multi-volume archive")
        if index > 0 and main.volume_number != index:
            raise RarError(
                f"{path.name}: contains volume number {main.volume_number} but is in position {index} "
                "(files renamed or in the wrong order?)"
            )
        if end.kind != BLOCK_END:
            raise RarError(f"{path.name}: has no end-of-archive block (truncated download or upload?)")
        more = bool(end.end_flags & END_MORE_VOLUMES)
        if index < len(volumes) - 1 and not more:
            raise RarError(f"{path.name}: says it is the last volume, but more volumes were supplied")
        if index == len(volumes) - 1 and more:
            raise RarError(f"{path.name}: says another volume follows; the last volume(s) are missing")

        for block in blocks:
            if block.encrypted:
                raise RarError("the archive is encrypted; this script cannot extract it (use WinRAR or 7-Zip)")
            if block.kind != BLOCK_FILE or block.is_directory:
                continue
            if block.method != 0:
                raise RarError(
                    f"'{block.name}' is compressed (method {block.method}); this script handles "
                    "stored archives only. Extract it with WinRAR or 7-Zip instead."
                )
            if member is None:
                member = block.name
            elif block.name != member:
                raise RarError(f"the archive holds more than one file ({member!r}, {block.name!r})")
            pieces.append((path, block))

    if not pieces:
        raise RarError("the archive contains no file")
    for position, (path, block) in enumerate(pieces):
        first, last = position == 0, position == len(pieces) - 1
        if first == bool(block.flags & HFL_FROM_PREVIOUS):
            raise RarError(f"{path.name}: unexpected split flags for the first piece")
        if last == bool(block.flags & HFL_TO_NEXT):
            raise RarError(f"{path.name}: unexpected split flags for the last piece (incomplete archive?)")
    return member, pieces


# ---------------------------------------------------------- extraction --
def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract(volumes, output, replace=False, progress=None):
    """Rebuild the archived file at ``output``. Returns a report dict."""
    member, pieces = inspect_archive(volumes)
    expected_size = pieces[0][1].unpacked_size
    output = Path(output)

    report = {
        "volumes": len(volumes),
        "volume_files": [p.name for p in volumes],
        "member": member,
        "expected_size_bytes": expected_size,
        "method": "store",
        "output": str(output),
    }

    partial = output.with_name(output.name + ".partial")
    output.parent.mkdir(parents=True, exist_ok=True)
    whole_crc, sha, written = 0, hashlib.sha256(), 0
    try:
        with open(partial, "wb") as out:
            for path, block in pieces:
                piece_crc = 0
                with open(path, "rb") as source:
                    source.seek(block.data_offset)
                    remaining = block.data_size
                    while remaining:
                        data = source.read(min(CHUNK, remaining))
                        if not data:
                            raise RarError(f"{path.name}: file ends inside the data area (truncated)")
                        remaining -= len(data)
                        piece_crc = zlib.crc32(data, piece_crc)
                        whole_crc = zlib.crc32(data, whole_crc)
                        sha.update(data)
                        out.write(data)
                        written += len(data)
                if block.flags & HFL_TO_NEXT and block.crc32 is not None and piece_crc != block.crc32:
                    raise RarError(f"{path.name}: data failed its CRC32 check (corrupted volume)")
                if progress:
                    progress(path.name, written, expected_size)

        if written != expected_size:
            raise RarError(f"rebuilt {written:,} bytes but the archive declares {expected_size:,}")
        final_crc = pieces[-1][1].crc32
        if final_crc is not None and whole_crc != final_crc:
            raise RarError(
                f"whole-file CRC32 mismatch (computed {whole_crc:08x}, archive says {final_crc:08x})"
            )

        report.update({
            "size_bytes": written,
            "crc32": f"{whole_crc:08x}",
            "crc32_verified_against_archive": final_crc is not None,
            "sha256": sha.hexdigest(),
        })
        report["zip_container"] = check_zip_container(partial)

        if output.exists():
            existing_sha = sha256_of(output)
            if existing_sha == report["sha256"]:
                report["status"] = "already_present_identical"
                partial.unlink()
                return report
            if not replace:
                partial.unlink()
                raise RarError(
                    f"{output} already exists and is a DIFFERENT file (sha256 {existing_sha[:16]}...). "
                    "It was not touched. Re-run with --replace to keep it under another name and "
                    "install the rebuilt file."
                )
            kept = output.with_name(f"{output.name}.replaced-{existing_sha[:8]}")
            output.rename(kept)
            report["previous_file_kept_as"] = str(kept)
        partial.replace(output)
        report["status"] = "reconstructed"
        return report
    except BaseException:
        if partial.exists():
            partial.unlink()
        raise


def check_zip_container(path):
    """If the file is a ZIP (PyTorch format), verify every entry's CRC32."""
    with open(path, "rb") as handle:
        if handle.read(4) != b"PK\x03\x04":
            return {"is_zip": False}
    try:
        with zipfile.ZipFile(path) as archive:
            bad = archive.testzip()
            return {"is_zip": True, "entries": len(archive.namelist()), "first_bad_entry": bad}
    except zipfile.BadZipFile as error:
        return {"is_zip": True, "error": str(error)}


# ------------------------------------------------------------------ cli --
def main(argv=None):
    backend = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source", nargs="?", default=str(backend.parent / "model_parts"),
                        help="folder with the volumes, or the first volume (default: ../model_parts)")
    parser.add_argument("output", nargs="?", default=str(backend / "models" / "xception_model.pt"),
                        help="file to create (default: models/xception_model.pt)")
    parser.add_argument("--list", action="store_true", help="only check the volumes; write nothing")
    parser.add_argument("--replace", action="store_true",
                        help="if the output exists and differs, keep it under another name and replace it")
    parser.add_argument("--json", metavar="FILE", help="also write the report as JSON")
    args = parser.parse_args(argv)

    try:
        volumes = discover_volumes(args.source)
        print(f"Found {len(volumes)} volumes: {volumes[0].name} ... {volumes[-1].name}")
        if args.list:
            member, pieces = inspect_archive(volumes)
            print(f"[ OK ] Archive is complete and stored (uncompressed). Member: {member}, "
                  f"{pieces[0][1].unpacked_size:,} bytes. Nothing was written (--list).")
            return 0
        report = extract(volumes, args.output, replace=args.replace,
                         progress=lambda name, done, total: print(f"  {name}: {done:,} / {total:,} bytes"))
    except RarError as error:
        print(f"[FAIL] {error}")
        return 1

    print()
    print(f"[ OK ] {report['status'].replace('_', ' ')}: {report['output']}")
    print(f"       size   {report['size_bytes']:,} bytes")
    print(f"       crc32  {report['crc32']} (verified against the archive: {report['crc32_verified_against_archive']})")
    print(f"       sha256 {report['sha256']}")
    zip_info = report["zip_container"]
    if zip_info.get("is_zip"):
        verdict = "all entries pass their CRC32" if not zip_info.get("first_bad_entry") and not zip_info.get("error") \
            else f"PROBLEM: {zip_info.get('first_bad_entry') or zip_info.get('error')}"
        print(f"       zip    {zip_info.get('entries', '?')} entries; {verdict}")
        if zip_info.get("first_bad_entry") or zip_info.get("error"):
            return 1
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nNext: python scripts\\validate_checkpoint.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
