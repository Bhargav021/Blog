// Timeline rail and interactive figures for the project story pages.
// Every figure has its numbers in the page text too, so a failure here never hides content.

type Row = (number | null)[]
type Effect = [string, string, number, number, number]
interface Results {
  regions: string[]
  patients: Row[]
  budget: Record<string, { rare: number; dice: number[] }>
  experiments: { six: Effect[]; rare: Effect[] }
  cases: { tag: string; start: number; dice: Row }[]
}

const NAMES = ["Enhancing", "Non-enhancing", "Cyst", "Edema", "Tumor core", "Whole tumor"]
const SHORT = ["ET", "NET", "Cyst", "Edema", "Core", "Whole"]
const TISSUE = ["et", "net", "cc", "ed", "agg", "agg"]
const SVG = "http://www.w3.org/2000/svg"
const calm = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches
const asset = (file: string) => new URL(`../assets/brats/${file}`, location.href).href

function svg(parent: Element, tag: string, attrs: Record<string, string | number>, text?: string) {
  const el = document.createElementNS(SVG, tag)
  for (const k in attrs) el.setAttribute(k, String(attrs[k]))
  if (text !== undefined) el.textContent = text
  parent.appendChild(el)
  return el as SVGElement
}

function html<K extends keyof HTMLElementTagNameMap>(
  parent: Element,
  tag: K,
  cls = "",
  text = "",
): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag)
  if (cls) el.className = cls
  if (text) el.textContent = text
  parent.appendChild(el)
  return el
}

/** One pressed button at a time. Calls `pick` right away with the first option. */
function buttons(
  parent: Element,
  label: string,
  options: [string, string][],
  pick: (v: string) => void,
) {
  const bar = html(parent, "div", "viz-buttons")
  bar.setAttribute("role", "group")
  bar.setAttribute("aria-label", label)
  const all = options.map(([value, text]) => {
    const b = html(bar, "button", "", text)
    b.type = "button"
    b.addEventListener("click", () => set(value))
    return [value, b] as const
  })
  function set(value: string) {
    all.forEach(([v, b]) => b.setAttribute("aria-pressed", String(v === value)))
    pick(value)
  }
  set(options[0][0])
}

/** Run once, the first time the element scrolls into view. */
function onSeen(el: Element, run: () => void) {
  const io = new IntersectionObserver(
    (entries) => {
      if (entries.some((e) => e.isIntersecting)) {
        io.disconnect()
        run()
      }
    },
    { threshold: 0.2 },
  )
  io.observe(el)
  window.addCleanup(() => io.disconnect())
}

function rail(nav: HTMLElement) {
  const items = [...nav.querySelectorAll<HTMLElement>("li[data-stage]")]
  const stages = items
    .map((li) => ({ li, target: document.getElementById(li.dataset.stage!) }))
    .filter((s): s is { li: HTMLElement; target: HTMLElement } => s.target !== null)
  const list = nav.querySelector<HTMLElement>("ol")
  if (!list || stages.length === 0) return
  let queued = false
  const update = () => {
    queued = false
    const line = window.innerHeight * 0.35
    const atEnd = window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 4
    let active = -1
    stages.forEach((s, i) => {
      if (s.target.getBoundingClientRect().top <= line) active = i
    })
    if (atEnd) active = stages.length - 1
    stages.forEach(({ li }, i) => {
      li.classList.toggle("is-past", i < active)
      li.classList.toggle("is-active", i === active)
      const a = li.querySelector("a")
      if (i === active) a?.setAttribute("aria-current", "step")
      else a?.removeAttribute("aria-current")
    })
    const dot = active < 0 ? 0 : stages[active].li.offsetTop + 10
    list.style.setProperty("--fill", `${dot}px`)
  }
  const queue = () => {
    if (!queued) {
      queued = true
      requestAnimationFrame(update)
    }
  }
  window.addEventListener("scroll", queue, { passive: true })
  window.addEventListener("resize", queue)
  // stage details expand with a transition, which moves the dots below them
  list.addEventListener("transitionend", queue)
  window.addCleanup(() => {
    window.removeEventListener("scroll", queue)
    window.removeEventListener("resize", queue)
  })
  update()
}

function countUp(el: HTMLElement) {
  const final = el.textContent ?? ""
  const goal = parseFloat(final.replace(/,/g, ""))
  if (calm() || Number.isNaN(goal)) return
  const digits = final.split(".")[1]?.length ?? 0
  onSeen(el, () => {
    const t0 = performance.now()
    const tick = (t: number) => {
      const p = Math.min((t - t0) / 1100, 1)
      const v = goal * (1 - Math.pow(1 - p, 3))
      el.textContent =
        p === 1
          ? final
          : v.toLocaleString("en-US", {
              minimumFractionDigits: digits,
              maximumFractionDigits: digits,
            })
      if (p < 1) requestAnimationFrame(tick)
    }
    requestAnimationFrame(tick)
  })
}

function regions(stage: HTMLElement, data: Results) {
  const W = 640
  const H = 400
  const top = 16
  const base = 300 // y of Dice 0
  const col = (W - 40) / 6
  const cx = (r: number) => 40 + col * (r + 0.5)
  const y = (d: number) => base - d * (base - top)
  const scored = data.regions.map((_, r) =>
    data.patients.map((p) => p[r]).filter((v) => v !== null),
  )
  const mean = scored.map((v) => v.reduce((a, b) => a + b, 0) / v.length)
  const median = scored.map((v) => {
    const s = [...v].sort((a, b) => a - b)
    const m = s.length >> 1
    return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2
  })

  const controls = html(stage, "div", "viz-controls")
  const s = svg(stage, "svg", {
    viewBox: `0 0 ${W} ${H}`,
    tabindex: 0,
    role: "img",
    "aria-label":
      "Dice score of every patient in six tumor regions. Left and right arrow keys step through patients.",
  })
  for (const t of [0, 0.25, 0.5, 0.75, 1]) {
    svg(s, "line", { x1: 40, x2: W, y1: y(t), y2: y(t), class: "grid" })
    svg(s, "text", { x: 32, y: y(t) + 4, class: "tick", "text-anchor": "end" }, String(t))
  }
  svg(s, "text", { x: 32, y: base + 26, class: "tick", "text-anchor": "end" }, "at 0")
  SHORT.forEach((n, r) =>
    svg(s, "text", { x: cx(r), y: H - 6, class: "name", "text-anchor": "middle" }, n),
  )

  // Dots at exactly 0 are packed in a block under the axis, so their number stays visible.
  type Dot = { p: number; r: number; x: number; y: number; el: SVGElement }
  const dots: Dot[] = []
  const wait = !calm()
  data.regions.forEach((_, r) => {
    const rows = new Map<number, number>()
    let zeros = 0
    data.patients.forEach((row, p) => {
      const d = row[r]
      if (d === null) return
      let px: number
      let py: number
      if (d === 0) {
        px = cx(r) - 36 + (zeros % 13) * 6
        py = base + 14 + Math.floor(zeros / 13) * 6
        zeros++
      } else {
        const bin = Math.round(y(d) / 5)
        const n = rows.get(bin) ?? 0
        rows.set(bin, n + 1)
        const step = Math.ceil(n / 2) * 5
        px = cx(r) + Math.max(-44, Math.min(44, n % 2 ? step : -step))
        py = y(d)
      }
      const el = svg(s, "circle", { cx: px, cy: py, r: 2.4, class: `dot t-${TISSUE[r]}` })
      if (wait) {
        el.classList.add("is-waiting")
        el.style.transitionDelay = `${r * 90 + (p % 40) * 9}ms`
      }
      dots.push({ p, r, x: px, y: py, el })
    })
  })
  if (wait) onSeen(s, () => dots.forEach((d) => d.el.classList.remove("is-waiting")))

  const marks = data.regions.map((_, r) => {
    const g = svg(s, "g", { class: "mark" })
    svg(g, "line", { x1: cx(r) - 42, x2: cx(r) + 42, y1: 0, y2: 0 })
    const t = svg(g, "text", { x: cx(r), y: -6, "text-anchor": "middle" })
    return { g, t }
  })
  buttons(
    controls,
    "Summary line",
    [
      ["mean", "Mean"],
      ["median", "Median"],
    ],
    (v) =>
      marks.forEach(({ g, t }, r) => {
        const value = (v === "mean" ? mean : median)[r]
        g.style.transform = `translateY(${y(value)}px)`
        t.textContent = value.toFixed(3)
      }),
  )

  const path = svg(s, "path", { class: "trace" })
  const note = html(stage, "p", "viz-note")
  note.setAttribute("aria-live", "polite")
  const idle = "Hover or tap a dot to follow one patient across all regions."
  note.textContent = idle
  let locked = -1
  const show = (p: number) => {
    const own = dots.filter((d) => d.p === p)
    s.classList.toggle("has-focus", p >= 0)
    dots.forEach((d) => d.el.classList.toggle("is-on", d.p === p))
    path.setAttribute("d", own.map((d, i) => `${i ? "L" : "M"}${d.x},${d.y}`).join(""))
    note.textContent =
      p < 0
        ? idle
        : `Patient ${p + 1}: ` +
          data.patients[p]
            .map((d, r) => `${NAMES[r]} ${d === null ? "not present" : d.toFixed(2)}`)
            .join(" · ")
  }
  const nearest = (e: PointerEvent) => {
    const b = s.getBoundingClientRect()
    const mx = ((e.clientX - b.left) / b.width) * W
    const my = ((e.clientY - b.top) / b.height) * H
    let best = -1
    let gap = 14 * 14
    for (const d of dots) {
      const q = (d.x - mx) ** 2 + (d.y - my) ** 2
      if (q < gap) {
        gap = q
        best = d.p
      }
    }
    return best
  }
  s.addEventListener("pointermove", (e) => locked < 0 && show(nearest(e as PointerEvent)))
  s.addEventListener("pointerleave", () => locked < 0 && show(-1))
  s.addEventListener("click", (e) => {
    const p = nearest(e as unknown as PointerEvent)
    locked = p === locked ? -1 : p
    show(locked)
  })
  s.addEventListener("keydown", (e) => {
    const key = (e as KeyboardEvent).key
    if (key === "Escape") locked = -1
    else if (key === "ArrowRight") locked = (locked + 1) % data.patients.length
    else if (key === "ArrowLeft") locked = locked <= 0 ? data.patients.length - 1 : locked - 1
    else return
    e.preventDefault()
    // the site's own shortcuts must not also react to these keys
    e.stopPropagation()
    show(locked)
  })
}

function budget(stage: HTMLElement, data: Results) {
  const controls = html(stage, "div", "viz-controls")
  const score = html(stage, "p", "viz-score")
  score.setAttribute("aria-live", "polite")
  const rows = html(stage, "div", "bars")
  const bars = NAMES.map((n, r) => {
    const row = html(rows, "div", "bar-row")
    html(row, "span", "bar-name", n)
    const track = html(row, "div", "bar-track")
    const fill = html(track, "div", `bar-fill t-${TISSUE[r]}`)
    const ghost = html(track, "div", "bar-ghost")
    ghost.style.left = `${data.budget.model.dice[r] * 100}%`
    return { fill, value: html(row, "span", "bar-value") }
  })
  html(stage, "p", "viz-note", "The thin marker on each bar shows the current model.")
  buttons(
    controls,
    "What is corrected",
    [
      ["model", "Current model"],
      ["outline", "Perfect outline"],
      ["names", "Perfect names"],
    ],
    (v) => {
      const b = data.budget[v]
      const gain = b.rare - data.budget.model.rare
      score.textContent = ""
      score.append("Rare-tissue score ")
      html(score, "strong", "", b.rare.toFixed(3))
      if (v !== "model") score.append(` (+${gain.toFixed(3)})`)
      bars.forEach(({ fill, value }, r) => {
        fill.style.width = `${b.dice[r] * 100}%`
        value.textContent = b.dice[r].toFixed(2)
      })
    },
  )
}

function slider(stage: HTMLElement) {
  const box = html(stage, "div", "compare")
  for (const [file, cls, alt] of [
    ["flair-zscore.webp", "", "FLAIR slice with z-score normalization"],
    ["flair-clahe.webp", "compare-top", "The same slice after CLAHE"],
  ]) {
    const img = html(box, "img", cls)
    img.loading = "lazy"
    img.src = asset(file)
    img.alt = alt
    img.width = img.height = 560
  }
  html(box, "span", "compare-tag left", "CLAHE")
  html(box, "span", "compare-tag right", "Z-score")
  html(box, "span", "compare-line")
  const range = html(box, "input")
  range.type = "range"
  range.min = "0"
  range.max = "100"
  range.value = "50"
  range.setAttribute("aria-label", "Share of the slice shown with CLAHE")
  const set = () => box.style.setProperty("--cut", `${range.value}%`)
  range.addEventListener("input", set)
  set()
}

function viewer(stage: HTMLElement, data: Results) {
  const LABEL: Record<string, string> = { good: "Strong", typical: "Typical", failed: "Failed" }
  const controls = html(stage, "div", "viz-controls")
  const screen = html(stage, "div", "scan")
  screen.setAttribute("role", "img")
  const base = html(screen, "div", "scan-layer")
  const over = html(screen, "div", "scan-layer")
  const range = html(stage, "input", "scan-range")
  range.type = "range"
  range.min = "0"
  range.max = "23"
  range.setAttribute("aria-label", "Slice")
  const key = html(stage, "p", "viz-key")
  NAMES.slice(0, 4).forEach((n, r) => {
    const k = html(key, "span", "", n)
    k.prepend(Object.assign(document.createElement("i"), { className: `t-${TISSUE[r]}` }))
  })
  const note = html(stage, "p", "viz-note")
  note.setAttribute("aria-live", "polite")
  let current = data.cases[0]
  let layer = "expert"
  const draw = () => {
    const i = +range.value
    const pos = `${(i % 6) * 20}% ${Math.floor(i / 6) * (100 / 3)}%`
    base.style.backgroundImage = `url("${asset(`${current.tag}-mri.webp`)}")`
    over.style.backgroundImage =
      layer === "none" ? "none" : `url("${asset(`${current.tag}-${layer}.webp`)}")`
    base.style.backgroundPosition = over.style.backgroundPosition = pos
    range.setAttribute("aria-valuetext", `Slice ${i + 1} of 24`)
    screen.setAttribute(
      "aria-label",
      `${LABEL[current.tag]} case, FLAIR slice ${i + 1} of 24, ` +
        (layer === "none" ? "no outline" : `${layer} outline`),
    )
  }
  buttons(
    controls,
    "Patient",
    data.cases.map((c) => [c.tag, LABEL[c.tag]]),
    (tag) => {
      current = data.cases.find((c) => c.tag === tag)!
      range.value = String(current.start)
      note.textContent =
        "Dice: " +
        current.dice
          .map((d, r) => `${NAMES[r]} ${d === null ? "not present" : d.toFixed(2)}`)
          .join(" · ")
      draw()
    },
  )
  buttons(
    controls,
    "Outline",
    [
      ["expert", "Expert"],
      ["model", "Model"],
      ["none", "Scan only"],
    ],
    (v) => {
      layer = v
      draw()
    },
  )
  range.addEventListener("input", draw)
}

function experiments(stage: HTMLElement, data: Results) {
  const panel = (title: string, rows: Effect[], min: number, max: number, ticks: number[]) => {
    html(stage, "p", "viz-panel-title", title)
    const box = html(stage, "div", "effects")
    const x = (v: number) => ((v - min) / (max - min)) * 100
    rows.forEach(([id, name, value, lo, hi], i) => {
      const b = html(box, "button", "effect")
      b.type = "button"
      b.setAttribute(
        "aria-label",
        `${name}: ${value.toFixed(3)}, 95% interval ${lo.toFixed(3)} to ${hi.toFixed(3)}. Open details.`,
      )
      html(b, "span", "effect-name", name)
      const plot = html(b, "span", "effect-plot")
      html(plot, "i", "effect-zero").style.left = `${x(0)}%`
      const bar = html(plot, "i", "effect-ci")
      bar.style.left = `${x(lo)}%`
      bar.style.width = `${x(hi) - x(lo)}%`
      html(plot, "i", "effect-dot").style.left = `${x(value)}%`
      plot.style.setProperty("--delay", `${i * 140}ms`)
      html(b, "span", "effect-value", value.toFixed(3).replace("-", "\u2212"))
      b.addEventListener("click", () => {
        const card = document.getElementById(id) as HTMLDetailsElement | null
        if (!card) return
        card.open = true
        card.scrollIntoView({ behavior: calm() ? "auto" : "smooth", block: "center" })
        card.querySelector("summary")?.focus({ preventScroll: true })
      })
    })
    const axis = html(box, "div", "effect-axis")
    const line = html(axis, "span", "effect-plot")
    ticks.forEach((t) => {
      html(line, "span", "", String(t).replace("-", "\u2212")).style.left = `${x(t)}%`
    })
  }
  panel(
    "Change in the six-region score",
    data.experiments.six,
    -0.03,
    0.02,
    [-0.03, -0.015, 0, 0.015],
  )
  panel(
    "Change in the rare-tissue score",
    data.experiments.rare,
    -0.12,
    0.02,
    [-0.12, -0.08, -0.04, 0],
  )
  html(
    stage,
    "p",
    "viz-note",
    "Dot: measured change. Line: 95% interval. Select a row for the details.",
  )
  if (!calm()) {
    stage.classList.add("is-waiting")
    onSeen(stage, () => stage.classList.remove("is-waiting"))
  }
}

const FIGURES: Record<string, (stage: HTMLElement, data: Results) => void> = {
  regions,
  budget,
  slider,
  viewer,
  experiments,
}

document.addEventListener("nav", async () => {
  const article = document.querySelector<HTMLElement>(".center > article.story-page")
  if (!article) return
  article.querySelectorAll<HTMLElement>(".story-rail").forEach(rail)
  article.querySelectorAll<HTMLElement>("[data-count]").forEach(countUp)

  const figures = [...article.querySelectorAll<HTMLElement>("figure[data-viz]")]
  if (figures.length === 0) return
  try {
    const res = await fetch(asset("results.json"))
    if (!res.ok) throw new Error(`results.json: ${res.status}`)
    const data: Results = await res.json()
    for (const figure of figures) {
      const draw = FIGURES[figure.dataset.viz!]
      if (!draw || !figure.isConnected) continue
      figure.querySelector(".viz-stage")?.remove()
      const stage = document.createElement("div")
      stage.className = "viz-stage"
      figure.prepend(stage)
      draw(stage, data)
    }
    // the figures just added height above a linked section
    if (location.hash)
      document.getElementById(decodeURIComponent(location.hash.slice(1)))?.scrollIntoView()
  } catch (e) {
    console.error("Story figures could not load; the page text holds the same numbers.", e)
  }
})
