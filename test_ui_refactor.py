"""
TDD Verification Suite for UI/UX Refactoring, Information Architecture,
Guardrails, WCAG AA Dark Mode, and Multi-Device Responsiveness.
"""

import os
import re

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _read_index():
    with open(os.path.join(BASE_DIR, "index.html"), "r", encoding="utf-8") as f:
        return f.read()


def test_design_doc_exists():
    design_path = os.path.join(BASE_DIR, "design.md")
    assert os.path.exists(design_path)
    with open(design_path, "r", encoding="utf-8") as f:
        content = f.read()
    assert "WCAG AA" in content
    assert "1024px" in content
    assert "768px" in content


def test_single_navigation_and_correct_badges():
    html = _read_index()
    # Duplicate second tab bar IDs must be gone
    assert 'id="btnTabUpload"' not in html
    assert 'id="btnTabTable"' not in html
    assert 'id="btnTabCompare"' not in html
    assert 'id="btnTabDispute"' not in html

    # Quarantine badge belongs to Tab 2, Audit log badge belongs to Tab 4
    assert 'id="navBadgeQuarantine"' in html
    assert 'id="navBadgeAuditCount"' in html
    assert 'id="badgeDisputeTabCount"' not in html


def test_indonesian_number_formatting():
    html = _read_index()
    assert "3.379 pcs" in html
    assert "3,379 pcs" not in html
    assert "toLocaleString('id-ID')" in html or 'toLocaleString("id-ID")' in html


def test_export_dropdown_guardrail_and_reset_overflow():
    html = _read_index()
    assert 'id="exportDropdownMenu"' in html
    assert 'id="exportGuardModal"' in html
    assert 'id="exportQuarantineBadge"' in html
    assert 'id="overflowMenu"' in html
    assert 'id="resetConfirmModal"' in html
    assert "confirmResetDefaultSamples" in html


def test_dark_mode_wcag_and_typography():
    html = _read_index()
    assert "animate-pulse" not in html
    assert "tabular-nums" in html
    assert 'data-theme="dark"' in html
    # High-contrast emerald/white rule for Dark Mode export button
    assert "#059669" in html or "#34D399" in html or "#34d399" in html


def test_mobile_bottom_nav_drawer_and_pinch_zoom():
    html = _read_index()
    assert 'id="mobileBottomNav"' in html
    assert 'id="mobileMetaDrawer"' in html
    assert "touchstart" in html
    assert "touchmove" in html
    assert "Math.hypot" in html
