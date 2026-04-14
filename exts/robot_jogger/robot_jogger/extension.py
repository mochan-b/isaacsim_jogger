"""
Robot Jogger Extension
Allows interactive robot jogging by dragging a ball attached to the end effector
"""

import omni.ext
import omni.ui as ui
import weakref
from omni.isaac.ui.menu import make_menu_item_description
from omni.kit.menu.utils import add_menu_items, remove_menu_items
from .jogger_widget import RobotJoggerWidget


class RobotJoggerExtension(omni.ext.IExt):
    """Extension that enables robot jogging via draggable end-effector ball"""

    WINDOW_NAME = "Robot Jogger"
    MENU_PATH = "Isaac Examples/Manipulation/Robot Jogger"

    def on_startup(self, ext_id: str):
        """Called when the extension is started"""
        self._ext_id = ext_id
        self._window = None
        self._widget = None
        self._menu_items = None

        self_ref = weakref.ref(self)

        # Create menu item
        self._menu_items = [
            make_menu_item_description(
                self._ext_id,
                "Robot Jogger",
                lambda: RobotJoggerExtension._on_menu_click_weak(self_ref)
            )
        ]

        # Auto-open window on startup. Add the menu item only after the UI
        # builds successfully so failed startup cannot leave a stale action.
        try:
            self._build_window()
            add_menu_items(self._menu_items, "Isaac/Manipulation")
        except Exception:
            self._destroy_window()
            self._menu_items = None
            raise

    @staticmethod
    def _on_menu_click_weak(self_ref):
        extension = self_ref()
        if extension is not None:
            extension._on_menu_click()

    def _on_menu_click(self):
        """Called when menu item is clicked"""
        if self._window is None:
            self._build_window()
        else:
            self._window.visible = not self._window.visible

    def _build_window(self):
        """Build the main UI window"""
        self._window = ui.Window(
            self.WINDOW_NAME,
            width=400,
            height=600,
            visible=True,
            dockPreference=ui.DockPreference.LEFT_BOTTOM
        )

        with self._window.frame:
            with ui.VStack(spacing=5, height=0):
                self._widget = RobotJoggerWidget()

    def on_shutdown(self):
        """Called when the extension is shutdown"""
        self._destroy_window()

        if self._menu_items:
            remove_menu_items(self._menu_items, "Isaac/Manipulation")
            self._menu_items = None

    def _destroy_window(self):
        """Destroy the UI window and contained widget."""
        if self._widget:
            self._widget.shutdown()
            self._widget = None

        if self._window:
            self._window.visible = False
            self._window.destroy()
            self._window = None
