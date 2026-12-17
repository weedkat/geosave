export function render({model}) {
    const scroll = document.createElement("div")
    const table = document.createElement("table")
    scroll.append(table)

    function select() {
        table.querySelector("[aria-current]")?.removeAttribute("aria-current")
        const row = table.tBodies[0]?.rows[model.index]
        if (!row) return
        row.querySelector("button").setAttribute("aria-current", "true")

        // Scroll the records, keeping the surrounding notebook in place.
        const top = row.offsetTop - table.tHead.offsetHeight
        const bottom = row.offsetTop + row.offsetHeight - scroll.clientHeight
        if (scroll.scrollTop > top) scroll.scrollTop = top
        else if (scroll.scrollTop < bottom) scroll.scrollTop = bottom
    }

    function populate() {
        table.replaceChildren()
        const records = model.rows
        if (!records.length) return
        const classes = "share" in records[0]
        table.setAttribute("aria-label",
            classes ? "Class area observations" : "Biomass observations")
        const metrics = classes
            ? ["Area (ha)", "% of observed"]
            : ["Mean (" + records[0].unit + ")"]
        const header = table.createTHead().insertRow()
        for (const title of ["Date (UTC)", ...metrics, "Coverage", "Observed (ha)", "Source Items"]) {
            const column = document.createElement("th")
            column.textContent = title
            header.append(column)
        }

        const body = table.createTBody()
        records.forEach((r, index) => {
            const row = body.insertRow()
            const date = document.createElement("button")
            date.type = "button"
            date.title = r.start + (r.start === r.end ? "" : " – " + r.end) + " UTC"
            date.textContent = r.label
            if (r.label.startsWith(r.start.slice(0, 10)) && r.end !== r.start) {
                date.textContent = r.start
                if (r.start.slice(0, 10) === r.end.slice(0, 10))
                    date.append(" – " + r.end.slice(11))
                else date.append(document.createElement("br"), "to " + r.end)
            }
            row.insertCell().append(date)
            row.onclick = () => { model.index = index }
            if (!r.sources) {
                for (const title of [...metrics, "Coverage", "Observed"])
                    row.insertCell().textContent = "—"
                row.insertCell().textContent = "No sources"
                return
            }
            row.insertCell().textContent = r.value == null ? "No data" : r.value.toFixed(2)
            if (classes)
                row.insertCell().textContent = r.share == null ? "—" : (r.share * 100).toFixed(2) + "%"
            row.insertCell().textContent = r.coverage_text
            const area = row.insertCell()
            area.textContent = r.observed_ha.toFixed(3)
            area.title = "Region area " + r.polygon_ha.toFixed(3) + " ha"
            row.insertCell().textContent = r.sources
        })
        requestAnimationFrame(select)
    }
    model.on("rows", populate)
    model.on("index", select)
    populate()
    return scroll
}
