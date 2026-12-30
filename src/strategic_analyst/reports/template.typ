// Report template. All content arrives as JSON in sys.inputs.report (see pdf.py).
#let d = json(bytes(sys.inputs.report))

#let ink = rgb("#0a1a52")
#let soft = rgb("#48557c")
#let line-colour = rgb("#d2daee")
#let wash = rgb("#eef2fd")
#let sea = rgb("#1a44cf")

#let sans = "Barlow"
// Typst reads "Barlow Semi Condensed" as the 87.5% width of Barlow.
#let narrow(..args) = text(font: sans, stretch: 87.5%, ..args)

#set document(title: d.title, author: if d.author != "" { d.author } else { "Strategic Consultant" })
#set text(font: "Libertinus Serif", size: 10.8pt, fill: ink, lang: "en")
#set par(leading: 0.68em, spacing: 1.05em, justify: false)

// ── Blocks → content ─────────────────────────────────────────────────────────

#let inline(nodes) = {
  for n in nodes {
    if n.type == "text" { n.text }
    else if n.type == "strong" { strong(inline(n.children)) }
    else if n.type == "emph" { emph(inline(n.children)) }
    else if n.type == "strike" { strike(inline(n.children)) }
    else if n.type == "codespan" { raw(n.text) }
    else if n.type == "break" { linebreak() }
    else if n.type == "link" {
      if n.href == "" { inline(n.children) }
      else { link(n.href, text(fill: sea, inline(n.children))) }
    }
  }
}

#let is-inline(n) = n.type in ("text", "strong", "emph", "strike", "codespan", "break", "link")

#let render(nodes) = {
  for n in nodes {
    if is-inline(n) { inline((n,)) }
    else if n.type == "paragraph" { par(inline(n.children)) }
    else if n.type == "heading" { heading(level: calc.max(1, n.level - 1), inline(n.children)) }
    else if n.type == "list" {
      if n.ordered { enum(start: n.start, ..n.items.map(i => render(i))) }
      else { list(..n.items.map(i => render(i))) }
    }
    else if n.type == "quote" {
      block(width: 100%, inset: (left: 14pt, y: 9pt, right: 12pt), fill: wash,
        stroke: (left: 3pt + sea), render(n.children))
    }
    else if n.type == "code" {
      block(width: 100%, inset: 10pt, fill: wash, raw(n.text, block: true))
    }
    else if n.type == "rule" { line(length: 100%, stroke: 0.6pt + line-colour) }
    else if n.type == "table" {
      let sides = n.align.map(a => if a == "right" { right } else if a == "center" { center } else { left })
      let cell(c) = text(font: sans, size: 9.2pt, number-type: "lining", number-width: "tabular", inline(c))
      block(width: 100%, above: 1.4em, below: 1.5em, breakable: n.rows.len() > 12,
        table(
          columns: n.head.len(),
          align: (x, _) => sides.at(x, default: left) + horizon,
          inset: (x: 7pt, y: 6.5pt),
          stroke: (_, y) => (
            top: if y == 0 { 1.2pt + ink } else { none },
            bottom: if y == 0 { 0.8pt + ink } else { 0.5pt + line-colour },
          ),
          table.header(..n.head.map(c => narrow(size: 9.2pt, weight: 600, inline(c)))),
          ..n.rows.map(r => range(n.head.len()).map(i => cell(r.at(i, default: ())))).flatten(),
        ))
    }
  }
}

#show heading: set text(font: sans, stretch: 87.5%, weight: 600, fill: ink)
#show heading: set par(leading: 0.4em)
#show heading.where(level: 1): it => block(above: 2.2em, below: 0.9em, sticky: true, text(size: 19pt, it.body))
#show heading.where(level: 2): it => block(above: 1.7em, below: 0.75em, sticky: true, text(size: 12.5pt, it.body))
#show heading.where(level: 3): it => block(above: 1.4em, below: 0.6em, sticky: true, text(size: 11pt, fill: soft, it.body))
#show raw: set text(font: "DejaVu Sans Mono", size: 8.4pt)
#set list(marker: text(fill: sea, sym.bullet), indent: 2pt, body-indent: 8pt, spacing: 0.75em)
#set enum(indent: 2pt, body-indent: 8pt, spacing: 0.75em,
  numbering: n => text(font: sans, size: 9.4pt, weight: 600, fill: sea, str(n) + "."))

// ── Cover ────────────────────────────────────────────────────────────────────

#set page(paper: "a4", margin: (x: 24mm, top: 24mm, bottom: 22mm))

#page(fill: ink, footer: none, {
  set text(fill: white, font: sans)
  text(size: 11pt, weight: 600, d.company)
  v(1fr)
  block(width: 92%, {
    set par(leading: 0.36em)
    narrow(size: if d.title.len() > 60 { 32pt } else { 40pt }, weight: 600, d.title)
  })
  if d.summary != "" {
    v(16pt)
    block(width: 86%, {
      set par(leading: 0.72em)
      text(font: "Libertinus Serif", size: 12.5pt, fill: rgb("#cfdaff"), d.summary)
    })
  }
  v(1.3fr)
  let cell(label, value) = if value != "" {
    text(size: 9pt, fill: rgb("#9db0ee"), label)
    linebreak()
    v(1pt)
    text(size: 11pt, weight: 500, value)
  }
  line(length: 100%, stroke: 0.6pt + rgb("#3a52a8"))
  v(8pt)
  grid(columns: (1.4fr, 1.2fr, 1fr), gutter: 14pt,
    cell("Prepared for", if d.client != "" { d.client } else { "Internal use" }),
    cell("Prepared by", d.author),
    cell("Date", d.date))
})

// ── Body ─────────────────────────────────────────────────────────────────────

#set page(
  footer: context {
    set text(font: sans, size: 8.4pt, fill: soft)
    line(length: 100%, stroke: 0.5pt + line-colour)
    v(3pt)
    grid(columns: (1fr, auto),
      if d.notice != "" { d.notice } else { d.title },
      [#counter(page).display() / #counter(page).final().first()])
  },
)

#let sections = d.blocks.filter(b => b.type == "heading" and b.level == 2)
#if sections.len() > 3 and d.blocks.len() > 45 {
  show outline.entry: it => block(above: 0.8em, link(it.element.location(),
    grid(columns: (1fr, auto), text(font: sans, size: 10.5pt, it.element.body),
      text(font: sans, size: 10.5pt, fill: soft, it.page()))))
  narrow(size: 17pt, weight: 600)[Contents]
  outline(title: none, depth: 1)
  v(1.2em)
}

#render(d.blocks)
