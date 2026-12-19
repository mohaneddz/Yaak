from __future__ import annotations

import re
from pathlib import Path
import pysubs2

from veil.models import EditManifest


def remap_and_redact_subtitles(
    subtitle_path: str | Path,
    output_path: str | Path,
    manifest: EditManifest,
) -> Path:
    """
    Apply subtitle text replacements from manifest.subtitle_ops and remap all
    remaining cue timestamps accurately across manifest.keep_segments (post-cut).
    """
    src = Path(subtitle_path)
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    subs = pysubs2.load(str(src), encoding="utf-8")
    out_subs = pysubs2.SSAFile()
    out_subs.info = subs.info.copy()
    out_subs.styles = subs.styles.copy()

    # Precompute cumulative timeline offset for each keep segment
    keep_with_offsets: list[tuple[float, float, float]] = []
    offset = 0.0
    for seg in manifest.keep_segments:
        keep_with_offsets.append((seg.start_s, seg.end_s, offset))
        offset += seg.end_s - seg.start_s

    for line in subs:
        cs = line.start / 1000.0
        ce = line.end / 1000.0
        text = line.text

        # 1. Apply any overlapping subtitle replacement ops
        for op in manifest.subtitle_ops:
            if ce <= op.start_s or cs >= op.end_s:
                continue
            if op.matched_text:
                terms = [t for t in op.matched_text.split("|") if t]
                if terms:
                    pat = re.compile(
                        r"\b(" + "|".join(re.escape(t) for t in terms) + r")\b",
                        flags=re.IGNORECASE,
                    )
                    text = pat.sub(op.replacement_text, text)
                else:
                    text = op.replacement_text
            else:
                text = op.replacement_text

        # 2. Remap cue intervals onto keep_segments
        if not manifest.skip_intervals:
            new_line = line.copy()
            new_line.text = text
            out_subs.append(new_line)
            continue

        for ks, ke, out_offset in keep_with_offsets:
            inter_s = max(cs, ks)
            inter_e = min(ce, ke)
            if inter_e - inter_s < 0.02:
                continue
            remapped_s = out_offset + (inter_s - ks)
            remapped_e = out_offset + (inter_e - ks)
            new_line = line.copy()
            new_line.start = int(round(remapped_s * 1000.0))
            new_line.end = int(round(remapped_e * 1000.0))
            new_line.text = text
            out_subs.append(new_line)

    out_subs.sort()
    out_subs.save(str(dst), encoding="utf-8")
    return dst
