import tkinter as tk
from tkinter import filedialog, colorchooser, simpledialog, messagebox
from PIL import Image, ImageTk, ImageDraw
import pickle
import os
import numpy as np


class AnnotationTool:
    """
    Thermogram Annotation Tool
    - Lasso-based accept/reject recolor of red-ish pixels (red->green / red->blue)
    - Click-and-drag pan with left button (when Pan tool active) and with Space-hold
    - Smooth, throttled zoom with crisp redraw
    - Scrollable toolbar with mouse/trackpad
    - Pencil/Eraser freehand drawing on overlay
    - Save/Load project (.annot) and PNG export
    - Side-by-side view support
    """

    # ---------- Red recolor helper ----------
    @staticmethod
    def recolor_red_in_polygon(img_rgba: Image.Image, polygon, target_rgb=(0, 255, 0),
                               r_min=160, diff_min=40):
        """Recolor red-ish pixels inside polygon to target_rgb, keep alpha."""
        if img_rgba is None:
            return None
        if img_rgba.mode != "RGBA":
            base = img_rgba.convert("RGBA")
        else:
            base = img_rgba.copy()

        if not polygon or len(polygon) < 3:
            return base

        mask = Image.new("L", (base.width, base.height), 0)
        ImageDraw.Draw(mask).polygon(polygon, outline=255, fill=255)
        mask_arr = np.array(mask, dtype=np.uint8)
        if mask_arr.sum() == 0:
            return base

        arr = np.array(base, dtype=np.uint8)
        r = arr[..., 0].astype(np.int16)
        g = arr[..., 1].astype(np.int16)
        b = arr[..., 2].astype(np.int16)
        a = arr[..., 3]
        max_gb = np.maximum(g, b)
        red_mask = (r >= r_min) & ((r - max_gb) >= diff_min) & (a > 0)
        inside = (mask_arr > 0)
        final = red_mask & inside
        if not np.any(final):
            return base
        arr[..., 0][final] = target_rgb[0]
        arr[..., 1][final] = target_rgb[1]
        arr[..., 2][final] = target_rgb[2]
        return Image.fromarray(arr, mode="RGBA")

    @staticmethod
    def revert_to_red_in_polygon(img_rgba: Image.Image, original_img_rgba: Image.Image, polygon,
                                 green_rgb=(0, 255, 0), blue_rgb=(0, 127, 255),
                                 max_dist=80):
        """Reverts green-ish or blue-ish pixels inside a polygon to their original color from a source image."""
        if img_rgba is None or original_img_rgba is None:
            return img_rgba
        if img_rgba.mode != "RGBA":
            base = img_rgba.convert("RGBA")
        else:
            base = img_rgba.copy()
        if not polygon or len(polygon) < 3:
            return base

        mask = Image.new("L", (base.width, base.height), 0)
        ImageDraw.Draw(mask).polygon(polygon, outline=255, fill=255)
        region = np.array(mask, dtype=np.uint8) > 0

        arr = np.array(base, dtype=np.uint8)
        a = arr[..., 3]
        inside = region & (a > 0)
        if not np.any(inside):
            return base

        # Compute squared distance to target colors
        gr, gg, gb = green_rgb
        br, bg, bb = blue_rgb
        dist2_green = ((arr[..., 0].astype(np.int16) - gr) ** 2 +
                       (arr[..., 1].astype(np.int16) - gg) ** 2 +
                       (arr[..., 2].astype(np.int16) - gb) ** 2)
        dist2_blue = ((arr[..., 0].astype(np.int16) - br) ** 2 +
                      (arr[..., 1].astype(np.int16) - bg) ** 2 +
                      (arr[..., 2].astype(np.int16) - bb) ** 2)

        thr2 = max_dist * max_dist
        is_greenish = (dist2_green <= thr2) & inside
        is_blueish = (dist2_blue <= thr2) & inside
        to_revert = is_greenish | is_blueish

        if np.any(to_revert):
            original_arr = np.array(original_img_rgba.convert("RGBA"), dtype=np.uint8)
            arr[to_revert] = original_arr[to_revert]

        return Image.fromarray(arr, mode="RGBA")

    @staticmethod
    def recolor_green_blue_to_red(img_rgba: Image.Image, polygon,
                                  green_rgb=(0, 255, 0), blue_rgb=(0, 127, 255),
                                  red_rgb=(255, 0, 0), tolerance=30):
        """Force green/blue pixels inside polygon back to a solid red, without needing the original image."""
        if img_rgba is None:
            return None
        if img_rgba.mode != "RGBA":
            base = img_rgba.convert("RGBA")
        else:
            base = img_rgba.copy()
        if not polygon or len(polygon) < 3:
            return base

        mask = Image.new("L", (base.width, base.height), 0)
        ImageDraw.Draw(mask).polygon(polygon, outline=255, fill=255)
        region = np.array(mask, dtype=np.uint8) > 0

        arr = np.array(base, dtype=np.uint8)
        a = arr[..., 3]
        inside = region & (a > 0)
        if not np.any(inside):
            return base

        arr_i16 = arr.astype(np.int16)
        gr, gg, gb = green_rgb
        br, bg, bb = blue_rgb
        tol = tolerance
        greenish = ((np.abs(arr_i16[..., 0] - gr) <= tol) &
                    (np.abs(arr_i16[..., 1] - gg) <= tol) &
                    (np.abs(arr_i16[..., 2] - gb) <= tol))
        blueish = ((np.abs(arr_i16[..., 0] - br) <= tol) &
                   (np.abs(arr_i16[..., 1] - bg) <= tol) &
                   (np.abs(arr_i16[..., 2] - bb) <= tol))
        to_recolor = (greenish | blueish) & inside
        if np.any(to_recolor):
            arr[..., 0][to_recolor] = red_rgb[0]
            arr[..., 1][to_recolor] = red_rgb[1]
            arr[..., 2][to_recolor] = red_rgb[2]
        return Image.fromarray(arr, mode="RGBA")

    @staticmethod
    def clear_orange_in_polygon(img_rgba: Image.Image, polygon,
                                orange_rgb=(255, 165, 0), tolerance=35,
                                make_transparent=True):
        """Make orange-ish pixels inside the polygon fully transparent or recolor."""
        if img_rgba is None:
            return None
        if img_rgba.mode != "RGBA":
            base = img_rgba.convert("RGBA")
        else:
            base = img_rgba.copy()
        if not polygon or len(polygon) < 3:
            return base

        mask = Image.new("L", (base.width, base.height), 0)
        ImageDraw.Draw(mask).polygon(polygon, outline=255, fill=255)
        region = np.array(mask, dtype=np.uint8) > 0

        arr = np.array(base, dtype=np.uint8)
        a = arr[..., 3]
        inside = region & (a > 0)
        if not np.any(inside):
            return base

        arr_i16 = arr.astype(np.int16)
        or_, og, ob = orange_rgb
        tol = tolerance
        orangeish = ((np.abs(arr_i16[..., 0] - or_) <= tol) &
                     (np.abs(arr_i16[..., 1] - og) <= tol) &
                     (np.abs(arr_i16[..., 2] - ob) <= tol)) & inside
        if np.any(orangeish):
            if make_transparent:
                arr[..., 0][orangeish] = 0
                arr[..., 1][orangeish] = 0
                arr[..., 2][orangeish] = 0
                arr[..., 3][orangeish] = 0
            else:
                arr[..., 0][orangeish] = orange_rgb[0]
                arr[..., 1][orangeish] = orange_rgb[1]
                arr[..., 2][orangeish] = orange_rgb[2]
        return Image.fromarray(arr, mode="RGBA")

    def __init__(self, root):
        """Initialize the Annotation Tool GUI."""
        self.root = root
        self.root.title("Annotation Tool (Lasso + Smooth Zoom + Pan)")

        # Left side: file list
        self.file_listbox_visible = True
        self.file_listbox = tk.Listbox(root, width=30)
        self.file_listbox.pack(side=tk.LEFT, fill=tk.Y)
        self.file_listbox.bind("<<ListboxSelect>>", self.on_file_select)

        # Right side: second file list (hidden by default)
        self.second_file_listbox_visible = False
        self.second_file_listbox = tk.Listbox(root, width=30)
        # Don't pack it initially - it will be packed when toggled on
        self.second_file_listbox.bind("<<ListboxSelect>>", self.on_second_file_select)

        # Label at top (above canvas)
        self.photo_name_label = tk.Label(root, text="", font=("Arial", 14, "bold"))
        self.photo_name_label.pack(side=tk.TOP, pady=2)

        # Center: canvas for image
        self.canvas = tk.Canvas(root, bg="white")
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Right side: toolbar
        self.create_toolbar()

        # Drawing settings
        self.color = "#FFF200"
        self.pen_size = 2
        self.eraser_size = 10
        self.drawing = False
        self.eraser_mode = False
        self.dragging = False

        # Active tool: pan | pencil | eraser | lasso
        self.active_tool = "pan"

        # Panning
        self.panning = False
        self.pan_last = (0, 0)

        # Images
        self.base_image_original = None
        self.base_image = None
        self.overlay_image = None
        self.overlay_draw = None
        self.overlay_tk = None
        self.second_image = None

        # Zoom & pan
        self.zoom_level = 1.0
        self.offset_x = 0
        self.offset_y = 0
        self.start_drag_x = 0
        self.start_drag_y = 0
        self._zoom_debounce_id = None

        # File navigation
        self.file_name = None
        self.folder_path = None
        self.image_files = []
        
        # Second image file navigation
        self.second_folder_path = None
        self.second_image_files = []

        # Undo/Redo store both layers
        self.undo_stack = []  # list[(base_copy, overlay_copy)]
        self.redo_stack = []

        # View mode
        self.view_mode = "single"

        # Lasso
        self.lasso_mode = False
        self.lasso_points = []
        self.lasso_preview_ids = []

        # Bindings
        self.canvas.bind("<ButtonPress-1>", self.start_action)
        self.canvas.bind("<B1-Motion>", self.do_action)
        self.canvas.bind("<ButtonRelease-1>", self.stop_action)

        # Right-click pan
        self.canvas.bind("<ButtonPress-3>", self.pan_start)
        self.canvas.bind("<B3-Motion>", self.pan_move)

        # Zoom
        self.canvas.bind("<MouseWheel>", self.on_mousewheel)  # Win/macOS
        self.canvas.bind("<Button-4>", self.on_mousewheel)    # Linux up
        self.canvas.bind("<Button-5>", self.on_mousewheel)    # Linux down

        # Undo/redo
        self.root.bind("<Control-z>", self.undo)
        self.root.bind("<Control-y>", self.redo)

        # Lasso / Accept / Reject / Toggle
        self.root.bind("l", lambda e: self.toggle_lasso())
        self.root.bind("a", lambda e: self.apply_lasso("accept"))
        self.root.bind("r", lambda e: self.apply_lasso("reject"))
        self.root.bind("v", lambda e: self.apply_revert())
        self.root.bind("c", lambda e: self.apply_clear_orange())
        self.root.bind("<Escape>", lambda e: self.cancel_lasso())

        # Space to pan
        self.root.bind("<space>", self.space_down)
        self.root.bind("<KeyRelease-space>", self.space_up)

    # ---------- Toolbar ----------
    def create_toolbar(self):
        """Create the toolbar with all the buttons and controls."""
        toolbar_frame = tk.Frame(self.root, padx=10, pady=10, bg='white')
        toolbar_frame.pack(side=tk.RIGHT, fill=tk.Y)

        toolbar_canvas = tk.Canvas(toolbar_frame, width=200, bg='white', highlightthickness=0)
        toolbar_canvas.pack(side=tk.LEFT, fill=tk.Y, expand=True, padx=5)

        v_scrollbar = tk.Scrollbar(toolbar_frame, orient=tk.VERTICAL, command=toolbar_canvas.yview, width=12)
        v_scrollbar.pack(side=tk.RIGHT, fill=tk.Y, padx=(0, 5))
        toolbar_canvas.configure(yscrollcommand=v_scrollbar.set)

        toolbar = tk.Frame(toolbar_canvas, bg='white', padx=5, pady=5)
        toolbar_canvas.create_window((0, 0), window=toolbar, anchor='nw')

        class RoundedButton(tk.Button):
            def __init__(self, master=None, **kwargs):
                super().__init__(master, **kwargs)
                self.config(relief='flat', bg='#e0e0e0', fg='black',
                            activebackground='#d0d0d0', activeforeground='black',
                            font=('Arial', 10), pady=8, bd=0)
                self.bind('<Enter>', lambda e: self.config(bg='#d0d0d0'))
                self.bind('<Leave>', lambda e: self.config(bg='#e0e0e0'))

        separator_style = {'height': 2, 'bg': '#e0e0e0'}

        # File ops
        RoundedButton(toolbar, text="Toggle File List", command=self.toggle_file_list).pack(fill=tk.X, pady=5)
        RoundedButton(toolbar, text="Toggle Second File List", command=self.toggle_second_file_list).pack(fill=tk.X, pady=5)
        RoundedButton(toolbar, text="Open Image", command=self.open_image_folder).pack(fill=tk.X, pady=5)
        RoundedButton(toolbar, text="Open Project", command=self.open_project).pack(fill=tk.X, pady=5)
        RoundedButton(toolbar, text="Save Project", command=self.save_project).pack(fill=tk.X, pady=5)
        RoundedButton(toolbar, text="Export PNG", command=self.export_png).pack(fill=tk.X, pady=5)

        tk.Frame(toolbar, **separator_style).pack(fill=tk.X, pady=10)

        # Lasso review
        tk.Label(toolbar, text="Review (Lasso)", bg='white', fg='black', font=('Arial', 10, 'bold')).pack(fill=tk.X)
        RoundedButton(toolbar, text="Toggle Lasso [L]", command=self.toggle_lasso).pack(fill=tk.X, pady=3)
        RoundedButton(toolbar, text="Accept [A]", command=lambda: self.apply_lasso("accept")).pack(fill=tk.X, pady=3)
        RoundedButton(toolbar, text="Reject [R]", command=lambda: self.apply_lasso("reject")).pack(fill=tk.X, pady=3)
        RoundedButton(toolbar, text="Revert to Red [V]", command=self.apply_revert).pack(fill=tk.X, pady=3)
        RoundedButton(toolbar, text="Clear Orange [C]", command=self.apply_clear_orange).pack(fill=tk.X, pady=3)
        RoundedButton(toolbar, text="Cancel [Esc]", command=self.cancel_lasso).pack(fill=tk.X, pady=3)

        tk.Frame(toolbar, **separator_style).pack(fill=tk.X, pady=10)

        # Drawing Tools
        tk.Label(toolbar, text="Draw Tools", bg='white', fg='black', font=('Arial', 10, 'bold')).pack(fill=tk.X)
        RoundedButton(toolbar, text="Choose Color", command=self.choose_color).pack(fill=tk.X, pady=5)
        RoundedButton(toolbar, text="Pencil", command=self.set_pencil).pack(fill=tk.X, pady=5)
        RoundedButton(toolbar, text="Eraser", command=self.set_eraser).pack(fill=tk.X, pady=5)
        RoundedButton(toolbar, text="Pencil Size", command=self.choose_size).pack(fill=tk.X, pady=5)
        RoundedButton(toolbar, text="Eraser +", command=lambda: self.change_eraser_size(1)).pack(fill=tk.X, pady=5)
        RoundedButton(toolbar, text="Eraser -", command=lambda: self.change_eraser_size(-1)).pack(fill=tk.X, pady=5)

        tk.Frame(toolbar, **separator_style).pack(fill=tk.X, pady=10)

        # View Controls
        tk.Label(toolbar, text="View", bg='white', fg='black', font=('Arial', 10, 'bold')).pack(fill=tk.X)
        RoundedButton(toolbar, text="Zoom In", command=lambda: self.change_zoom(1.25)).pack(fill=tk.X, pady=5)
        RoundedButton(toolbar, text="Zoom Out", command=lambda: self.change_zoom(0.8)).pack(fill=tk.X, pady=5)
        RoundedButton(toolbar, text="Pan Tool", command=self.set_pan_tool).pack(fill=tk.X, pady=5)
        RoundedButton(toolbar, text="Add Second Image", command=self.add_second_image).pack(fill=tk.X, pady=5)
        RoundedButton(toolbar, text="Toggle View Mode", command=self.toggle_view_mode).pack(fill=tk.X, pady=5)

        def on_toolbar_configure(event):
            toolbar_canvas.configure(scrollregion=toolbar_canvas.bbox("all"))

        toolbar.bind("<Configure>", on_toolbar_configure)

        # ---- Mouse/trackpad scrolling inside toolbar ----
        def _on_tool_scroll(event):
            if hasattr(event, 'delta') and event.delta != 0:
                step = -1 if event.delta > 0 else +1
                toolbar_canvas.yview_scroll(step, "units")
            else:
                step = -1 if getattr(event, 'num', None) == 4 else +1
                toolbar_canvas.yview_scroll(step, "units")

        def _bind_wheel(widget):
            widget.bind("<Enter>", lambda e: widget.bind_all("<MouseWheel>", _on_tool_scroll))
            widget.bind("<Leave>", lambda e: widget.unbind_all("<MouseWheel>"))
            widget.bind("<Button-4>", _on_tool_scroll)
            widget.bind("<Button-5>", _on_tool_scroll)

        _bind_wheel(toolbar_canvas)

    # ---------- Tool setters ----------
    def set_pan_tool(self):
        """Set the active tool to pan."""
        self.active_tool = "pan"
        self.eraser_mode = False
        self.lasso_mode = False
        self.canvas.config(cursor="fleur")

    def set_pencil(self):
        """Set the active tool to pencil."""
        self.active_tool = "pencil"
        self.eraser_mode = False
        self.lasso_mode = False
        self.canvas.config(cursor="arrow")

    def set_eraser(self):
        """Set the active tool to eraser."""
        self.active_tool = "eraser"
        self.eraser_mode = True
        self.lasso_mode = False
        self.canvas.config(cursor="dotbox")

    # ---------- Lasso helpers ----------
    def toggle_lasso(self):
        """Toggle the lasso tool on and off."""
        self.lasso_mode = not self.lasso_mode
        self.active_tool = "lasso" if self.lasso_mode else "pan"
        self.lasso_points = []
        self.clear_lasso_preview()
        self.photo_name_label.config(text=self.status_text())

    def cancel_lasso(self):
        """Cancel the current lasso selection."""
        self.lasso_points = []
        self.clear_lasso_preview()
        self.photo_name_label.config(text=self.status_text())

    def clear_lasso_preview(self):
        """Clear the lasso preview from the canvas."""
        for cid in self.lasso_preview_ids:
            try:
                self.canvas.delete(cid)
            except Exception:
                pass
        self.lasso_preview_ids = []

    def add_lasso_point_canvas(self, cx, cy):
        """Add a point to the lasso from canvas coordinates."""
        ix = (cx - self.offset_x) / self.zoom_level
        iy = (cy - self.offset_y) / self.zoom_level
        self.lasso_points.append((ix, iy))
        self.draw_lasso_preview()

    def draw_lasso_preview(self):
        """Draw the lasso preview on the canvas."""
        self.clear_lasso_preview()
        if len(self.lasso_points) == 0:
            return
        pts = [(int(x * self.zoom_level + self.offset_x),
                int(y * self.zoom_level + self.offset_y)) for (x, y) in self.lasso_points]
        if len(pts) > 1:
            self.lasso_preview_ids.append(self.canvas.create_line(*sum(pts, ()), fill="yellow", width=2))
        x, y = pts[-1]
        r = 3
        self.lasso_preview_ids.append(self.canvas.create_oval(x - r, y - r, x + r, y + r, fill="yellow", outline=""))

    # ---------- File ops ----------
    def open_image_folder(self):
        """Open a folder of images and load the first one."""
        file_path = filedialog.askopenfilename(filetypes=[
            ("All supported files", "*.jpg *.png *.jpeg *.annot"),
            ("Image files", "*.jpg *.png *.jpeg"),
            ("Annotation files", "*.annot")
        ])
        if not file_path:
            return

        folder = os.path.dirname(file_path)
        self.image_files = [f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".png", ".jpeg", ".annot"))]

        def sort_key(x):
            base = os.path.splitext(x)[0]
            digits = ''.join(filter(str.isdigit, base))
            return (int(digits) if digits else float('inf'), base)

        self.image_files.sort(key=sort_key)
        self.folder_path = folder

        self.file_listbox.delete(0, tk.END)
        for f in self.image_files:
            self.file_listbox.insert(tk.END, f)

        index = self.image_files.index(os.path.basename(file_path))
        self.file_listbox.selection_set(index)
        self.file_listbox.activate(index)

        if file_path.lower().endswith('.annot'):
            self.open_annotation_file(file_path)
        else:
            self.load_image(file_path)

    def on_file_select(self, event):
        """Handle file selection from the listbox."""
        selection = self.file_listbox.curselection()
        if selection:
            index = selection[0]
            file_path = os.path.join(self.folder_path, self.image_files[index])
            if file_path.lower().endswith('.annot'):
                self.open_annotation_file(file_path)
            else:
                self.load_image(file_path)

    def open_annotation_file(self, file_path):
        """Open an annotation file and load the data."""
        try:
            with open(file_path, 'rb') as f:
                data = pickle.load(f)
            if isinstance(data, tuple) and len(data) == 3:
                self.base_image, self.overlay_image, _ = data
                self.base_image_original = self.base_image.copy()
            else:
                self.base_image_original, self.overlay_image = data
                self.base_image = self.base_image_original.copy()

            self.file_name = os.path.splitext(os.path.basename(file_path))[0]
            self.photo_name_label.config(text=self.file_name)

            self.base_image = self.base_image.convert("RGBA")
            self.overlay_image = self.overlay_image.convert("RGBA")
            self.overlay_draw = ImageDraw.Draw(self.overlay_image)

            self.zoom_level = 1.0
            self.offset_x = 0
            self.offset_y = 0
            self.display_image()
        except Exception as e:
            tk.messagebox.showerror("Error", f"Failed to open annotation file: {str(e)}")

    def load_image(self, file_path):
        """Load an image from a file path."""
        self.file_name = os.path.splitext(os.path.basename(file_path))[0]
        self.photo_name_label.config(text=self.file_name)

        self.base_image_original = Image.open(file_path).convert("RGBA")
        self.base_image = self.base_image_original.copy()
        self.overlay_image = Image.new("RGBA", self.base_image.size, (0, 0, 0, 0))
        self.overlay_draw = ImageDraw.Draw(self.overlay_image)

        self.zoom_level = 1.0
        self.offset_x = 0
        self.offset_y = 0
        self.display_image()

    def add_second_image(self):
        """Add a second image for side-by-side view."""
        # If second file list is visible and has a folder, use the file dialog
        # Otherwise, if second file list is not visible, use file dialog as before
        if not self.second_file_listbox_visible:
            file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.png *.jpeg")])
            if not file_path:
                return
            self.second_image = Image.open(file_path).convert("RGBA")
            self.display_image()
        else:
            # If second file list is visible, suggest using it or open folder dialog
            # For now, just open the folder dialog to allow selecting a file
            self.open_second_image_folder()

    def toggle_view_mode(self):
        """Toggle between single and side-by-side view mode."""
        if self.second_image:
            self.view_mode = "side_by_side" if self.view_mode == "single" else "single"
            self.display_image()

    def toggle_file_list(self):
        """Toggle the visibility of the file listbox."""
        self.file_listbox_visible = not self.file_listbox_visible
        if self.file_listbox_visible:
            self.file_listbox.pack(side=tk.LEFT, fill=tk.Y)
        else:
            self.file_listbox.pack_forget()

    def toggle_second_file_list(self):
        """Toggle the visibility of the second file listbox."""
        self.second_file_listbox_visible = not self.second_file_listbox_visible
        if self.second_file_listbox_visible:
            # Pack on the right side, before the toolbar
            self.second_file_listbox.pack(side=tk.RIGHT, fill=tk.Y)
            # If folder not set, prompt to open a folder
            if not self.second_folder_path:
                self.open_second_image_folder()
        else:
            self.second_file_listbox.pack_forget()

    def open_second_image_folder(self):
        """Open a folder of images for the second image and populate the second file list."""
        file_path = filedialog.askopenfilename(filetypes=[
            ("Image files", "*.jpg *.png *.jpeg"),
            ("All supported files", "*.jpg *.png *.jpeg")
        ])
        if not file_path:
            return

        folder = os.path.dirname(file_path)
        self.second_image_files = [f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".png", ".jpeg"))]

        def sort_key(x):
            base = os.path.splitext(x)[0]
            digits = ''.join(filter(str.isdigit, base))
            return (int(digits) if digits else float('inf'), base)

        self.second_image_files.sort(key=sort_key)
        self.second_folder_path = folder

        self.second_file_listbox.delete(0, tk.END)
        for f in self.second_image_files:
            self.second_file_listbox.insert(tk.END, f)

        # Select and load the chosen file
        if os.path.basename(file_path) in self.second_image_files:
            index = self.second_image_files.index(os.path.basename(file_path))
            self.second_file_listbox.selection_set(index)
            self.second_file_listbox.activate(index)
            self.load_second_image(file_path)

    def on_second_file_select(self, event):
        """Handle file selection from the second file listbox."""
        selection = self.second_file_listbox.curselection()
        if selection:
            index = selection[0]
            file_path = os.path.join(self.second_folder_path, self.second_image_files[index])
            self.load_second_image(file_path)

    def load_second_image(self, file_path):
        """Load the second image from a file path."""
        try:
            self.second_image = Image.open(file_path).convert("RGBA")
            self.display_image()
        except Exception as e:
            tk.messagebox.showerror("Error", f"Failed to load second image: {str(e)}")

    # ---------- Display ----------
    def display_image(self, quality="high"):
        """Display the image on the canvas."""
        if self.base_image is None or self.overlay_image is None:
            return

        combined = Image.alpha_composite(self.base_image, self.overlay_image)
        if self.zoom_level != 1.0:
            new_size = (int(self.base_image.width * self.zoom_level),
                        int(self.base_image.height * self.zoom_level))
            resample = Image.Resampling.NEAREST if quality == "low" else Image.Resampling.LANCZOS
            combined = combined.resize(new_size, resample)

        if self.view_mode == "side_by_side" and self.second_image:
            second = self.second_image
            if self.zoom_level != 1.0:
                resample = Image.Resampling.NEAREST if quality == "low" else Image.Resampling.LANCZOS
                second = second.resize((int(second.width * self.zoom_level),
                                        int(second.height * self.zoom_level)), resample)
            h = max(combined.height, second.height)
            w = combined.width + second.width
            side_by_side = Image.new("RGBA", (w, h), (255, 255, 255, 255))
            side_by_side.paste(combined, (0, 0))
            side_by_side.paste(second, (combined.width, 0))
            img = side_by_side
        else:
            img = combined

        self.overlay_tk = ImageTk.PhotoImage(img)
        self.canvas.delete("all")
        self.canvas.create_image(self.offset_x, self.offset_y, anchor=tk.NW, image=self.overlay_tk)
        self.draw_lasso_preview()

    # ---------- Colors / tools ----------
    def choose_color(self):
        """Open a color chooser to select the drawing color."""
        color = colorchooser.askcolor(color=self.color)[1]
        if color:
            self.color = color

    def choose_size(self):
        """Open a dialog to choose the pencil size."""
        size = simpledialog.askinteger("Pencil Size", "Enter size in pixels:", minvalue=1, maxvalue=50)
        if size:
            self.pen_size = size

    def change_eraser_size(self, delta):
        """Change the eraser size by a given delta."""
        self.eraser_size = max(1, self.eraser_size + delta)

    # ---------- Undo/Redo ----------
    def save_state(self):
        if self.base_image is not None and self.overlay_image is not None:
            self.undo_stack.append((self.base_image.copy(), self.overlay_image.copy()))
            self.redo_stack.clear()

    def undo(self, event=None):
        if self.undo_stack:
            self.redo_stack.append((self.base_image.copy(), self.overlay_image.copy()))
            self.base_image, self.overlay_image = self.undo_stack.pop()
            self.overlay_draw = ImageDraw.Draw(self.overlay_image)
            self.display_image()

    def redo(self, event=None):
        if self.redo_stack:
            self.undo_stack.append((self.base_image.copy(), self.overlay_image.copy()))
            self.base_image, self.overlay_image = self.redo_stack.pop()
            self.overlay_draw = ImageDraw.Draw(self.overlay_image)
            self.display_image()

    # ---------- Mouse + pan/zoom ----------
    def space_down(self, event):
        self.panning = True
        self.canvas.config(cursor="fleur")
        self.pan_last = (event.x, event.y)

    def space_up(self, event):
        self.panning = False
        self.canvas.config(cursor="arrow")

    def pan_start(self, event):
        self.panning = True
        self.pan_last = (event.x, event.y)
        self.canvas.config(cursor="fleur")

    def pan_move(self, event):
        if not self.panning:
            return
        dx = event.x - self.pan_last[0]
        dy = event.y - self.pan_last[1]
        self.offset_x += dx
        self.offset_y += dy
        self.pan_last = (event.x, event.y)
        self.display_image(quality="low")

    def start_action(self, event):
        # Lasso first
        if self.active_tool == "lasso":
            self.add_lasso_point_canvas(event.x, event.y)
            return
        # Pan with left button if in pan tool or Space held
        if self.active_tool == "pan" or self.panning:
            self.panning = True
            self.pan_last = (event.x, event.y)
            self.canvas.config(cursor="fleur")
            return
        # Draw
        if self.active_tool in ("pencil", "eraser"):
            self.save_state()
            self.drawing = True
            self.last_x = int((event.x - self.offset_x) / self.zoom_level)
            self.last_y = int((event.y - self.offset_y) / self.zoom_level)

    def do_action(self, event):
        if self.active_tool == "lasso":
            self.add_lasso_point_canvas(event.x, event.y)
            return
        if self.panning:
            dx = event.x - self.pan_last[0]
            dy = event.y - self.pan_last[1]
            self.offset_x += dx
            self.offset_y += dy
            self.pan_last = (event.x, event.y)
            self.display_image(quality="low")
            return
        if self.drawing and self.overlay_draw and self.active_tool in ("pencil", "eraser"):
            x = int((event.x - self.offset_x) / self.zoom_level)
            y = int((event.y - self.offset_y) / self.zoom_level)
            if self.active_tool == "eraser":
                self.overlay_draw.line((self.last_x, self.last_y, x, y), fill=(0, 0, 0, 0), width=self.eraser_size)
            else:
                self.overlay_draw.line((self.last_x, self.last_y, x, y), fill=self.color, width=self.pen_size)
            self.last_x, self.last_y = x, y
            self.display_image(quality="low")

    def stop_action(self, event):
        if self.panning:
            self.panning = False
            self.canvas.config(cursor="arrow")
            self.display_image(quality="high")
        self.drawing = False

    def on_mousewheel(self, event):
        if hasattr(event, 'delta') and event.delta != 0:
            factor = 1.25 if event.delta > 0 else 0.8
        else:
            factor = 1.25 if getattr(event, 'num', None) == 4 else 0.8

        mouse_x = self.canvas.canvasx(event.x)
        mouse_y = self.canvas.canvasy(event.y)
        img_x = (mouse_x - self.offset_x) / self.zoom_level
        img_y = (mouse_y - self.offset_y) / self.zoom_level

        new_zoom = max(0.1, min(8.0, self.zoom_level * factor))
        self.offset_x = mouse_x - img_x * new_zoom
        self.offset_y = mouse_y - img_y * new_zoom
        self.zoom_level = new_zoom

        # Fast preview redraw
        self.display_image(quality="low")
        # Debounce sharp redraw
        if self._zoom_debounce_id:
            self.root.after_cancel(self._zoom_debounce_id)
        self._zoom_debounce_id = self.root.after(120, lambda: self.display_image(quality="high"))

    def change_zoom(self, factor):
        # Button-based zoom (centered on canvas center)
        canvas_w = self.canvas.winfo_width() or 1
        canvas_h = self.canvas.winfo_height() or 1
        mouse_x = self.offset_x + canvas_w // 2
        mouse_y = self.offset_y + canvas_h // 2
        class E: pass
        e = E(); e.x = mouse_x; e.y = mouse_y; e.delta = 120 if factor > 1 else -120
        self.on_mousewheel(e)

    # ---------- Lasso apply ----------
    def apply_lasso(self, action: str):
        if not self.lasso_points or len(self.lasso_points) < 3:
            self.photo_name_label.config(text=self.status_text() + " | Draw a lasso first")
            return
        target = (0, 255, 0) if action == "accept" else (0, 127, 255)
        self.save_state()
        self.overlay_image = self.recolor_red_in_polygon(self.overlay_image, self.lasso_points, target_rgb=target)
        self.base_image = self.recolor_red_in_polygon(self.base_image, self.lasso_points, target_rgb=target)
        self.overlay_draw = ImageDraw.Draw(self.overlay_image)
        self.cancel_lasso()
        self.display_image()

    def apply_revert(self):
        """Force green/blue pixels inside the lasso back to solid red."""
        if not self.lasso_points or len(self.lasso_points) < 3:
            self.photo_name_label.config(text=self.status_text() + " | Draw a lasso first")
            return
        self.save_state()
        self.base_image = self.recolor_green_blue_to_red(self.base_image, self.lasso_points)
        self.overlay_image = self.recolor_green_blue_to_red(self.overlay_image, self.lasso_points)
        self.overlay_draw = ImageDraw.Draw(self.overlay_image)
        self.cancel_lasso()
        self.display_image()

    def apply_clear_orange(self):
        """Clear orange overlay strokes inside the lasso."""
        if not self.lasso_points or len(self.lasso_points) < 3:
            self.photo_name_label.config(text=self.status_text() + " | Draw a lasso first")
            return
        self.save_state()
        self.overlay_image = self.clear_orange_in_polygon(self.overlay_image, self.lasso_points)
        if self.base_image is not None:
            self.base_image = self.clear_orange_in_polygon(self.base_image, self.lasso_points)
        self.overlay_draw = ImageDraw.Draw(self.overlay_image)
        self.cancel_lasso()
        self.display_image()

    # ---------- Save/Open/Export ----------
    def save_project(self):
        if self.base_image is None or self.overlay_image is None:
            return
        default_name = f"{self.file_name}.annot" if self.file_name else "project.annot"
        file_path = filedialog.asksaveasfilename(defaultextension=".annot", initialfile=default_name,
                                                 filetypes=[("Annotation Project", "*.annot")])
        if file_path:
            with open(file_path, 'wb') as f:
                pickle.dump((self.base_image, self.overlay_image, {"colors": "v1"}), f)

    def open_project(self):
        file_path = filedialog.askopenfilename(filetypes=[("Annotation Project", "*.annot")])
        if not file_path:
            return
        self.file_name = os.path.splitext(os.path.basename(file_path))[0]
        with open(file_path, 'rb') as f:
            data = pickle.load(f)
        if isinstance(data, tuple) and len(data) == 3:
            self.base_image, self.overlay_image, _ = data
            self.base_image_original = self.base_image.copy()
        else:
            self.base_image_original, self.overlay_image = data
            self.base_image = self.base_image_original.copy()
        self.base_image = self.base_image.convert("RGBA")
        self.overlay_image = self.overlay_image.convert("RGBA")
        self.overlay_draw = ImageDraw.Draw(self.overlay_image)
        self.zoom_level = 1.0
        self.offset_x = 0
        self.offset_y = 0
        self.display_image()

    def export_png(self):
        if self.base_image and self.overlay_image:
            base_rgba = self.base_image.convert("RGBA")
            combined = Image.alpha_composite(base_rgba, self.overlay_image)
            default_name = f"{self.file_name}_Lab.png" if self.file_name else "export_Lab.png"
            file_path = filedialog.asksaveasfilename(defaultextension=".png", initialfile=default_name,
                                                     filetypes=[("PNG files", "*.png")])
            if file_path:
                combined.save(file_path)

    # ---------- Status ----------
    def status_text(self):
        return f"{self.file_name or ''} — Lasso: {'ON' if self.lasso_mode else 'OFF'} | Points: {len(self.lasso_points)}"


if __name__ == "__main__":
    root = tk.Tk()
    AnnotationTool(root)
    root.mainloop()
