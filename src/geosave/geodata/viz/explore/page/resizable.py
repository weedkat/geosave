"""Vertical resize handles for inline pages and the tabs under a map."""

import panel as pn
import param


class ResizableHeight(pn.custom.JSComponent):
    """Resize a child from its bottom edge, or from the top for a footer."""

    object = pn.viewable.Child()
    footer = param.Boolean(False)
    height_ratio = param.Number(default=None, allow_None=True)
    dragged_height = param.Integer(default=None, allow_None=True)

    _esm = """
    export function render({model, view}) {
        // JupyterLab sees the output host instead of inputs in its shadow DOM.
        // Let the focused editor handle keys such as 0, Backspace and Ctrl+A.
        if (!model.footer) view.el.setAttribute("data-lm-suppress-shortcuts", "true")

        // VS Code's notebook webview includes thousands of offscreen pixels.
        // Its output height variable tracks the editor's actual cell limit.
        if (model.height_ratio != null) {
            view.el.style.height = `max(300px, calc(var(--notebook-cell-output-max-height, 100vh) * ${model.height_ratio}))`
        }
        const frame = document.createElement("div")
        frame.className = model.footer ? "frame footer" : "frame"
        const content = document.createElement("div")
        content.className = "content"
        content.append(model.get_child("object"))
        const handle = document.createElement("div")
        handle.className = "handle"
        handle.title = model.footer ? "Drag to resize the map and tables" : "Drag to resize"
        const guide = document.createElement("div")
        guide.className = "guide"
        frame.append(content, handle, guide)

        const observer = new ResizeObserver(() => view.invalidate_layout())
        observer.observe(content)
        model.on("remove", () => observer.disconnect())

        handle.addEventListener("pointerdown", (start) => {
            start.preventDefault()
            handle.setPointerCapture(start.pointerId)
            const box = frame.getBoundingClientRect()
            // Leave room in the enclosing Column for the map.
            const column = view.el.getRootNode().host
            const max = model.footer ? Math.max(80, column.clientHeight - 120) : Infinity
            let height = box.height
            guide.style.display = "block"
            const move = (event) => {
                if (model.footer) {
                    height = Math.min(max, Math.max(80, box.bottom - event.clientY))
                    guide.style.bottom = height + "px"
                } else {
                    height = Math.max(300, event.clientY - box.top)
                    guide.style.top = height + "px"
                }
            }
            const release = () => {
                handle.removeEventListener("pointermove", move)
                handle.removeEventListener("lostpointercapture", release)
                guide.style.display = "none"
                if (model.height_ratio != null) view.el.style.removeProperty("height")
                if (model.footer) frame.style.setProperty("--geosave-table-height", "none")
                model.dragged_height = Math.round(height)
            }
            move(start)
            handle.addEventListener("pointermove", move)
            handle.addEventListener("lostpointercapture", release)
        })
        return frame
    }
    """

    _stylesheets = [
        """
        .frame { position: absolute; inset: 0; display: flex; flex-direction: column; }
        .content { flex: 1 1 0; min-height: 0; display: flex; }
        .content > * { flex: 1 1 auto; }
        .footer { position: relative; flex-direction: column-reverse; height: 100%; }
        .footer .content { display: block; overflow: auto; flex-basis: auto; }
        .handle {
            flex: 0 0 10px; cursor: ns-resize; touch-action: none;
            background: linear-gradient(transparent 4px, #8886 4px, #8886 6px, transparent 6px)
                center / 48px 100% no-repeat;
        }
        .handle:hover { background-color: #8882; }
        .guide {
            display: none; position: absolute; left: 0; right: 0; height: 0;
            border-top: 2px dashed #1976d2; z-index: 100; pointer-events: none;
        }
        """
    ]

    @param.depends("dragged_height", watch=True)
    def _follow_drag(self) -> None:
        self.height_ratio = None
        self.height = self.dragged_height
