function element(tag, className, text) {
  const node = document.createElement(tag)
  node.className = className
  if (text != null) node.textContent = text
  return node
}

function button(title, icon, action, text) {
  const node = element("button", "")
  node.type = "button"
  node.title = title
  node.setAttribute("aria-label", title)
  const glyph = element("span", "icon", icon)
  glyph.setAttribute("aria-hidden", "true")
  node.append(glyph)
  if (text) node.append(document.createTextNode(text))
  if (action) node.onclick = action
  return node
}

function rename(title, item, model) {
  const field = element("input", "rename")
  field.setAttribute("aria-label", "Group name")
  field.value = item.name
  title.replaceWith(field)
  function finish(save) {
    if (!field.isConnected) return
    const name = field.value.trim()
    field.onblur = null
    field.replaceWith(title)
    if (save && name && name !== item.name)
      model.send_msg({action: "rename", id: item.id, name})
  }
  field.onblur = () => finish(true)
  field.onkeydown = event => {
    event.stopPropagation()
    if (event.key === "Escape" || event.key === "Enter") {
      event.preventDefault()
      finish(event.key === "Enter")
      title.focus()
    }
  }
  field.focus()
  field.select()
}

function appendActions(row, item, send, edit) {
  const more = button("Actions for " + item.label, "more_vert")
  const menu = element("div", "menu")
  menu.popover = "auto"
  more.popoverTargetElement = menu

  function choice(text, icon, action) {
    menu.append(button(text, icon, () => {
      menu.hidePopover()
      action()
    }, text))
  }
  if (item.analysis) {
    const label = item.analysis === "classes" ? "Class area over time" : "Time series"
    choice(label, "show_chart", () => send("series"))
  }
  choice("Rename", "edit", edit)
  choice("Zoom to layer", "zoom_in_map", () => send("zoom"))
  choice(item.members ? "Remove group" : "Remove layer", "delete_outline", () => send("remove"))
  menu.firstElementChild.autofocus = true
  row.append(more, menu)
}

function sourceRow(table, child, send) {
  const entry = element("div", "row child")
  entry.dataset.table = table
  entry.dataset.row = child.row
  const inspect = button("Inspect " + child.label, child.icon, () => send("inspect", child.row))
  inspect.className = "main"
  if (child.time) inspect.title += " · " + child.time
  inspect.append(element("span", "title", child.label))
  const jump = button("Show on map " + child.label, "my_location", () => send("locate", child.row))
  entry.append(inspect, jump)
  if (child.enabled != null) {
    entry.append(button((child.enabled ? "Exclude " : "Include ") + child.label,
      child.enabled ? "visibility" : "visibility_off", () => send("source", child.row)))
  }
  return entry
}

export function render({model}) {
  const stack = element("div", "layers")
  const expanded = new Set()

  function drawLayers() {
    const scroll = stack.scrollTop
    stack.replaceChildren()
    if (!model.layers.length && model.has_tables)
      stack.append(element("p", "hint", "Check rows in the data panel to add layers."))

    for (const item of model.layers) {
      const send = (action, row = null) => model.send_msg({action, id: item.id, row})
      const row = element("div", "row")
      row.dataset.id = item.id
      const open = expanded.has(item.id)
      const title = button(item.label, item.icon, () => send("select"))
      title.className = "main"
      const content = element("span", "")
      content.append(element("span", "title", item.label), element("small", "", item.summary))
      title.append(content)

      const edit = () => rename(title, item, model)
      if (item.members?.length) {
        const toggle = button((open ? "Collapse " : "Expand ") + item.label,
          open ? "expand_more" : "chevron_right", () => {
            if (open) expanded.delete(item.id)
            else expanded.add(item.id)
            drawLayers()
          })
        toggle.setAttribute("aria-expanded", String(open))
        row.append(toggle)
      }
      else row.append(element("span", "spacer"))
      title.ondblclick = edit
      title.onkeydown = event => { if (event.key === "F2") edit() }

      row.append(title)
      if (item.table)
        row.append(button("Open " + item.table + " table", "table_chart", () => send("table")))
      row.append(button((item.visible ? "Hide " : "Show ") + item.label,
        item.visible ? "visibility" : "visibility_off", () => send("visibility")))
      appendActions(row, item, send, edit)
      stack.append(row)
      if (open && item.members) {
        for (const child of item.members) stack.append(sourceRow(item.table, child, send))
        if (item.more) {
          const browse = element("div", "row child")
          browse.append(button("Browse " + item.table, "table_rows", () => send("table"), "View all in table"))
          stack.append(browse)
        }
      }
    }
    highlight()
    stack.scrollTop = scroll
  }

  function highlight() {
    for (const row of stack.querySelectorAll("[data-id]"))
      row.classList.toggle("active", row.dataset.id === model.current)
    const [table, index] = model.inspected
    for (const child of stack.querySelectorAll("[data-row]")) {
      const selected = table === child.dataset.table && index === Number(child.dataset.row)
      child.querySelector(".main").setAttribute("aria-pressed", String(selected))
    }
  }

  model.on("layers", drawLayers)
  model.on("current", highlight)
  model.on("inspected", highlight)
  drawLayers()
  return stack
}
