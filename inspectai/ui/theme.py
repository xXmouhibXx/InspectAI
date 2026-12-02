"""Dark industrial theme (high contrast, large touch-friendly controls)."""

BG = "#14181f"
PANEL = "#1c222b"
PANEL_2 = "#242b36"
BORDER = "#323b48"
TEXT = "#e6e9ee"
TEXT_MUTED = "#8d97a5"
ACCENT = "#3d8bfd"
PASS = "#2ea55f"
FAIL = "#e04848"
WARN = "#e0a23a"

QSS = f"""
* {{ font-family: "Segoe UI", "Inter", "Noto Sans", sans-serif; font-size: 13px; color: {TEXT}; }}
QMainWindow, QWidget#Root, QDialog, QMessageBox {{ background: {BG}; }}
QWidget#Sidebar {{ background: {PANEL}; border-right: 1px solid {BORDER}; }}
QLabel#Logo {{ font-size: 20px; font-weight: 700; padding: 18px 16px 4px 16px; }}
QLabel#LogoSub {{ color: {TEXT_MUTED}; padding: 0 16px 18px 16px; font-size: 11px; }}
QPushButton#Nav {{
    text-align: left; padding: 12px 18px; border: none; border-left: 3px solid transparent;
    background: transparent; font-size: 14px; color: {TEXT_MUTED};
}}
QPushButton#Nav:hover {{ background: {PANEL_2}; color: {TEXT}; }}
QPushButton#Nav:checked {{ border-left: 3px solid {ACCENT}; background: {PANEL_2}; color: {TEXT}; font-weight: 600; }}
QLabel#PageTitle {{ font-size: 20px; font-weight: 700; }}
QLabel#Muted {{ color: {TEXT_MUTED}; }}
QFrame#Card {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 10px; }}
QLabel#CardTitle {{ color: {TEXT_MUTED}; font-size: 11px; font-weight: 600; letter-spacing: 1px; }}
QPushButton {{
    background: {PANEL_2}; border: 1px solid {BORDER}; border-radius: 6px; padding: 8px 14px;
}}
QPushButton:hover {{ border-color: {ACCENT}; }}
QPushButton:disabled {{ color: {TEXT_MUTED}; border-color: {PANEL_2}; }}
QPushButton#Primary {{ background: {ACCENT}; border: none; font-weight: 600; color: white; }}
QPushButton#Primary:hover {{ background: #5a9dfd; }}
QPushButton#Primary:disabled {{ background: #2a4a7a; color: #9fb3d1; }}
QPushButton#Danger {{ background: transparent; border: 1px solid {FAIL}; color: {FAIL}; }}
QPushButton#Big {{ font-size: 16px; padding: 14px; }}
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit, QDateEdit {{
    background: {PANEL_2}; border: 1px solid {BORDER}; border-radius: 6px; padding: 6px 8px; min-height: 20px;
}}
QComboBox QAbstractItemView {{ background: {PANEL_2}; selection-background-color: {ACCENT}; }}
QTableWidget {{
    background: {PANEL}; gridline-color: {BORDER}; border: 1px solid {BORDER}; border-radius: 8px;
    alternate-background-color: {PANEL_2}; selection-background-color: #2a4a7a;
}}
QHeaderView::section {{ background: {PANEL_2}; border: none; border-bottom: 1px solid {BORDER}; padding: 8px; font-weight: 600; }}
QProgressBar {{ background: {PANEL_2}; border: 1px solid {BORDER}; border-radius: 6px; text-align: center; height: 18px; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 5px; }}
QSlider::groove:horizontal {{ height: 6px; background: {PANEL_2}; border-radius: 3px; }}
QSlider::handle:horizontal {{ background: {ACCENT}; width: 18px; margin: -7px 0; border-radius: 9px; }}
QCheckBox::indicator, QRadioButton::indicator {{ width: 16px; height: 16px; }}
QPlainTextEdit {{ background: {BG}; border: 1px solid {BORDER}; border-radius: 6px; font-family: Consolas, monospace; font-size: 12px; }}
QStatusBar {{ background: {PANEL}; color: {TEXT_MUTED}; border-top: 1px solid {BORDER}; }}
QToolTip {{ background: {PANEL_2}; color: {TEXT}; border: 1px solid {BORDER}; padding: 6px; }}
"""
