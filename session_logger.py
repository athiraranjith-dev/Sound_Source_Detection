"""
session_logger.py
-----------------
Drop-in Excel session logger for the Interview Sound Source Detector.
Tracks CANDIDATE / NON-CANDIDATE identification events with timestamps
and audio-visual analytics, then saves them to a formatted .xlsx file.

INTEGRATION POINTS (search for the tags below in your main script):
  [LOG-INIT]   — paste the logger setup block right after the main() variables
  [LOG-EVENT]  — paste the log_event() call inside the identity-resolution block
  [LOG-SAVE]   — paste the save call just before cap.release()
"""

import os
import time
from datetime import datetime
from openpyxl import Workbook
from openpyxl.styles import (
    Font, PatternFill, Alignment, Border, Side, numbers
)
from openpyxl.utils import get_column_letter


# ─────────────────────────────────────────────────────────────────────────────
# 1. SessionLogger class  (put this near the top of your main script,
#    after all imports but before main())
# ─────────────────────────────────────────────────────────────────────────────

class SessionLogger:
    """Records per-frame identification events and writes a formatted .xlsx."""

    COLUMNS = [
        "Event #",
        "Timestamp",
        "Elapsed (s)",
        "Identity",
        "Similarity Score",
        "ECAPA Score",
        "Prosodic Score",
        "MFCC Score",
        "Volume (dB)",
        "Pitch (Hz)",
        "Audio Angle (°)",
        "Video Angle (°)",
        "Distance (m)",
        "VAD Speech",
        "Candidate ID",
        "Notes",
    ]

    def __init__(self, output_path: str = "session_log.xlsx"):
        self.output_path = output_path
        self.session_start = time.time()
        self.rows: list[dict] = []
        self._last_identity = None   # used to detect transitions only
        self._event_counter = 0

    # ── public API ────────────────────────────────────────────────────────────

    def log_event(
        self,
        identity: str,          # "CANDIDATE" / "NON-CANDIDATE" / "SILENT" / …
        similarity: float = 0.0,
        sim_ecapa: float | None = None,
        sim_prosodic: float | None = None,
        sim_mfcc: float | None = None, 
        db_sm: float | None = None,
        pitch_sm: float | None = None,
        angle_sm: float | None = None,
        video_angle_sm: float | None = None,
        distance_sm: float | None = None,
        is_speech: bool = False,
        candidate_id: int | None = None,
        note: str = "",
    ):
        """
        Call this every frame (or only on transitions — see LOG-EVENT comment).
        Only CANDIDATE and NON-CANDIDATE rows are written to the sheet; all
        others are silently ignored so the log stays clean.
        """

        self._event_counter += 1
        now = datetime.now()
        elapsed = round(time.time() - self.session_start, 2)

        # Auto-generate a note on identity transitions
        if note == "" and identity != self._last_identity and self._last_identity is not None:
            note = f"Transition from {self._last_identity}"

        self.rows.append({
            "Event #":          self._event_counter,
            "Timestamp":        now.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
            "Elapsed (s)":      elapsed,
            "Identity":         identity,
            "Similarity Score": round(similarity, 4) if similarity else "",
            "ECAPA Score":      round(sim_ecapa, 4) if sim_ecapa is not None else "",
            "Prosodic Score":   round(sim_prosodic, 4) if sim_prosodic is not None else "",
            "MFCC Score":       round(sim_mfcc, 4) if sim_mfcc is not None else "",
            "Volume (dB)":      round(db_sm, 1) if db_sm is not None else "",
            "Pitch (Hz)":       int(pitch_sm) if pitch_sm is not None else "",
            "Audio Angle (°)":  round(angle_sm, 1) if angle_sm is not None else "",
            "Video Angle (°)":  round(video_angle_sm, 1) if video_angle_sm is not None else "",
            "Distance (m)":     round(distance_sm, 2) if distance_sm is not None else "",
            "VAD Speech":       "YES" if is_speech else "NO",
            "Candidate ID":     candidate_id if candidate_id is not None else "",
            "Notes":            note,
        })
        self._last_identity = identity

    def save(self):
        """Write the collected events to a formatted .xlsx file."""
        wb = Workbook()
        ws = wb.active
        ws.title = "Session Log"

        self._write_header(ws)
        self._write_data(ws)
        self._write_summary(wb, ws)
        self._autosize_columns(ws)

        wb.save(self.output_path)
        print(f"✅ Session log saved → {os.path.abspath(self.output_path)}")

    # ── private helpers ───────────────────────────────────────────────────────

    _DARK_HEADER   = "1F3864"   # dark navy
    _CAND_GREEN    = "C6EFCE"   # light green fill
    _NON_CAND_RED  = "FFCCCC"   # light red fill
    _ALT_ROW       = "F2F2F2"   # zebra stripe
    _ACCENT        = "2E75B6"   # blue accent for summary

    def _header_fill(self, hex_color: str):
        return PatternFill("solid", fgColor=hex_color)

    def _thin_border(self):
        thin = Side(style="thin", color="CCCCCC")
        return Border(left=thin, right=thin, top=thin, bottom=thin)

    def _write_header(self, ws):
        # Title row
        ws.merge_cells("A1:P1")
        title_cell = ws["A1"]
        title_cell.value = (
            f"Interview Session Log  |  Started: "
            f"{datetime.fromtimestamp(self.session_start).strftime('%Y-%m-%d %H:%M:%S')}"
        )
        title_cell.font = Font(name="Arial", bold=True, size=13, color="FFFFFF")
        title_cell.fill = self._header_fill(self._DARK_HEADER)
        title_cell.alignment = Alignment(horizontal="center", vertical="center")
        ws.row_dimensions[1].height = 24

        # Column header row
        for col_idx, col_name in enumerate(self.COLUMNS, start=1):
            cell = ws.cell(row=2, column=col_idx, value=col_name)
            cell.font = Font(name="Arial", bold=True, size=10, color="FFFFFF")
            cell.fill = self._header_fill(self._ACCENT)
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = self._thin_border()
        ws.row_dimensions[2].height = 30
        ws.freeze_panes = "A3"

    def _write_data(self, ws):
        for row_idx, record in enumerate(self.rows, start=3):
            is_candidate = record["Identity"] == "CANDIDATE"
            row_fill_hex = self._CAND_GREEN if is_candidate else self._NON_CAND_RED
            if row_idx % 2 == 0 and not is_candidate:
                row_fill_hex = "FFE0E0"  # slightly lighter red for alternating non-cand
            elif row_idx % 2 == 0 and is_candidate:
                row_fill_hex = "D8F0DC"

            for col_idx, col_name in enumerate(self.COLUMNS, start=1):
                value = record.get(col_name, "")
                cell = ws.cell(row=row_idx, column=col_idx, value=value)
                cell.font = Font(name="Arial", size=9)
                cell.fill = self._header_fill(row_fill_hex)
                cell.border = self._thin_border()
                cell.alignment = Alignment(horizontal="center", vertical="center")

            # Identity cell — bold & coloured text
            id_cell = ws.cell(row=row_idx, column=4)
            id_cell.font = Font(
                name="Arial", size=9, bold=True,
                color="00703C" if is_candidate else "CC0000"
            )
        ws.auto_filter.ref = f"A2:{get_column_letter(len(self.COLUMNS))}2"

    def _write_summary(self, wb: Workbook, ws_log):
        ws = wb.create_sheet("Summary")

        total = len(self.rows)
        n_cand = sum(1 for r in self.rows if r["Identity"] == "CANDIDATE")
        n_non  = total - n_cand
        duration = round(time.time() - self.session_start, 1)

        sim_scores = [r["Similarity Score"] for r in self.rows
                      if isinstance(r["Similarity Score"], float)]

        summary_rows = [
            ("Session Start",      datetime.fromtimestamp(self.session_start).strftime("%Y-%m-%d %H:%M:%S")),
            ("Session Duration",   f"{duration} s"),
            ("Total Events",       total),
            ("CANDIDATE Events",   n_cand),
            ("NON-CANDIDATE Events", n_non),
            ("Avg Similarity",     f"{sum(sim_scores)/len(sim_scores):.4f}" if sim_scores else "N/A"),
            ("Max Similarity",     f"{max(sim_scores):.4f}" if sim_scores else "N/A"),
            ("Min Similarity",     f"{min(sim_scores):.4f}" if sim_scores else "N/A"),
            ("Log File",           os.path.abspath(self.output_path)),
        ]

        ws.merge_cells("A1:B1")
        hdr = ws["A1"]
        hdr.value = "Session Summary"
        hdr.font = Font(name="Arial", bold=True, size=12, color="FFFFFF")
        hdr.fill = self._header_fill(self._DARK_HEADER)
        hdr.alignment = Alignment(horizontal="center")
        ws.row_dimensions[1].height = 22

        for row_idx, (label, value) in enumerate(summary_rows, start=2):
            lbl_cell = ws.cell(row=row_idx, column=1, value=label)
            val_cell = ws.cell(row=row_idx, column=2, value=value)
            lbl_cell.font = Font(name="Arial", bold=True, size=10)
            val_cell.font = Font(name="Arial", size=10)
            lbl_cell.fill = self._header_fill("DEEAF1")
            lbl_cell.border = self._thin_border()
            val_cell.border = self._thin_border()

        ws.column_dimensions["A"].width = 28
        ws.column_dimensions["B"].width = 38

    def _autosize_columns(self, ws):
        col_widths = {
            "A": 8,   "B": 26,  "C": 12,  "D": 16,
            "E": 16,            # Similarity Score
            "F": 13,            # ECAPA Score      ← new
            "G": 13,            # Prosodic Score   ← new
            "H": 13,            # MFCC Score       ← new
            "I": 13,            # Volume (dB)
            "J": 12,            # Pitch
            "K": 14,            # Audio Angle
            "L": 14,            # Video Angle
            "M": 13,            # Distance
            "N": 11,            # VAD Speech
            "O": 13,            # Candidate ID
            "P": 30,            # Notes
        }
        for col_letter, width in col_widths.items():
            ws.column_dimensions[col_letter].width = width
