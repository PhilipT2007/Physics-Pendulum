"""
Shared tkinter widgets for the simulations.
"""

import tkinter as tk


class ClickButton(tk.Label):
    """A button that always registers clicks.

    tk.Button only fires if it saw the mouse arrive first (an <Enter> event).
    With some Tk/macOS versions that event is missed when the cursor has not
    moved, so the click is silently ignored. This button instead checks, when
    the mouse button is released, whether the pointer is inside the widget,
    using the event's own coordinates.

    Drop-in for the tk.Button options used here: text, width, command, and
    .config(text=...).
    """

    BG = "#2b2f3a"
    BG_HOVER = "#363b48"
    BG_PRESSED = "#4a5060"
    FG = "#e6e6e6"

    def __init__(self, master, command=None, **kw):
        kw.setdefault("bg", self.BG)
        kw.setdefault("fg", self.FG)
        kw.setdefault("padx", 10)
        kw.setdefault("pady", 4)
        kw.setdefault("relief", "raised")
        kw.setdefault("bd", 1)
        kw.setdefault("cursor", "hand2")
        super().__init__(master, **kw)
        self.command = command
        self.pressed = False
        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<ButtonRelease-1>", self._on_release)
        # Hover colours are cosmetic only; clicks do not depend on them.
        self.bind("<Enter>", lambda e: self.pressed or self.config(bg=self.BG_HOVER))
        self.bind("<Leave>", lambda e: self.pressed or self.config(bg=self.BG))

    def _inside(self, event) -> bool:
        return 0 <= event.x < self.winfo_width() and 0 <= event.y < self.winfo_height()

    def _on_press(self, event):
        self.pressed = True
        self.config(bg=self.BG_PRESSED, relief="sunken")

    def _on_release(self, event):
        was_pressed, self.pressed = self.pressed, False
        inside = self._inside(event)
        self.config(bg=self.BG_HOVER if inside else self.BG, relief="raised")
        if was_pressed and inside and self.command:
            self.command()
