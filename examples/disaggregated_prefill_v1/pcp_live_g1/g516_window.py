# SPDX-License-Identifier: Apache-2.0
"""Measure local changes in inter-token delay around one append, using complete intervals."""

from g2_metrics import _stream

WIDTH = 16
METRICS = ("bg_pre16_ms", "bg_event16_ms", "bg_event16_excess_ms")


def window_metrics(turns):
    """Anchor each stream independently at the gap containing send, with no interpolation."""
    append, streams = turns["append"], turns["bg"]
    unavailable = dict.fromkeys(METRICS)
    if not streams or _stream(append)[0]["merged_chunks"]:
        return unavailable
    send, first = append["send_ns"], append["first_ns"]
    before_ns = event_ns = 0
    for row in streams:
        info, gaps = _stream(row)
        if info["merged_chunks"]:
            return unavailable
        i = next((j for j, (a, b) in enumerate(gaps) if a <= send < b), None)
        if i is None or i < WIDTH or i + WIDTH > len(gaps):
            return unavailable
        start, end = gaps[i][0], gaps[i + WIDTH - 1][1]
        if end < first:
            return unavailable
        # The gap containing send belongs wholly to the event, even when it starts before send.
        before_ns += start - gaps[i - WIDTH][0]
        event_ns += end - start
    scale = len(streams) * WIDTH * 1_000_000
    return dict(
        bg_pre16_ms=before_ns / scale,
        bg_event16_ms=event_ns / scale,
        bg_event16_excess_ms=(event_ns - before_ns) / scale,
    )
