"""Colours and Qt style sheet (dark, low-contrast chrome so the image stands out)."""
BG = "#0f1115"
PANEL = "#161a22"
PANEL_2 = "#1d2230"
BORDER = "#262c3a"
TEXT = "#e6e9f0"
MUTED = "#8a93a6"
ACCENT = "#7c9cff"
FACE = "#3ddc97"        # detection boxes
RAW = "#ffb454"         # raw cascade hits
DANGER = "#ff6b6b"

QSS = f"""
* {{ color: {TEXT}; font-size: 13px; }}
QMainWindow, QWidget#root {{ background: {BG}; }}
QFrame#panel {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 12px; }}
QFrame#card {{ background: {PANEL_2}; border: 1px solid {BORDER}; border-radius: 10px; }}
QFrame#card[selected="true"] {{ border: 1px solid {FACE}; }}
QLabel#title {{ font-size: 17px; font-weight: 600; }}
QLabel#subtitle, QLabel#muted {{ color: {MUTED}; }}
QLabel#section {{ color: {MUTED}; font-size: 11px; font-weight: 600; letter-spacing: 1px; }}
QLabel#statValue {{ font-size: 22px; font-weight: 600; }}
QLabel#statLabel {{ color: {MUTED}; font-size: 11px; }}
QLabel#error {{ background: #3a1d22; color: {DANGER}; border: 1px solid #5a2a31;
               border-radius: 8px; padding: 8px 10px; }}
QPushButton {{ background: {PANEL_2}; border: 1px solid {BORDER}; border-radius: 8px;
               padding: 7px 14px; }}
QPushButton:hover {{ border-color: {ACCENT}; }}
QPushButton:disabled {{ color: {MUTED}; }}
QPushButton#primary {{ background: {ACCENT}; color: #0b0e14; border: none; font-weight: 600; }}
QPushButton#primary:hover {{ background: #95b0ff; }}
QPushButton#primary:disabled {{ background: #3a4560; color: #8a93a6; }}
QSpinBox, QDoubleSpinBox {{ background: {PANEL_2}; border: 1px solid {BORDER}; border-radius: 6px;
                            padding: 4px 6px; min-width: 70px; }}
QCheckBox {{ spacing: 7px; }}
QCheckBox::indicator {{ width: 14px; height: 14px; border: 1px solid #3a4256; border-radius: 4px; background: {PANEL_2}; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}
QCheckBox::indicator:hover {{ border-color: {ACCENT}; }}
QTabWidget::pane {{ border: none; }}
QTabBar::tab {{ background: transparent; color: {MUTED}; padding: 8px 14px; border: none;
                border-bottom: 2px solid transparent; }}
QTabBar::tab:selected {{ color: {TEXT}; border-bottom: 2px solid {ACCENT}; }}
QScrollArea {{ border: none; background: transparent; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 8px; }}
QScrollBar::handle:vertical {{ background: {BORDER}; border-radius: 4px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QProgressBar {{ background: {BORDER}; border: none; border-radius: 3px; max-height: 6px; }}
QProgressBar::chunk {{ background: {FACE}; border-radius: 3px; }}
QStatusBar {{ color: {MUTED}; }}
QToolTip {{ background: {PANEL_2}; color: {TEXT}; border: 1px solid {BORDER}; }}
"""
