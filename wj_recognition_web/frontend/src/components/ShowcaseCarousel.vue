<script setup>
import { nextTick, onBeforeUnmount, onMounted, ref } from 'vue'
import { CLASSES } from '../data/classes'

// 可拖动的弧形轮播：拖动时跟手，松手后带惯性；轻点卡片会弹出这类文具的介绍
const band = ref(null)
const opened = ref(null)

function open(item) {
  opened.value = item
  nextTick(() => document.querySelector('.sc-modal')?.focus())
}
function close() {
  opened.value = null
}

let stop = null

function mount(el) {
  const PITCH = 196
  const list = [...CLASSES, ...CLASSES]
  const PERIOD = list.length * PITCH
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches
  const push = (t) => t * (1 + 0.083 * (t / 706) ** 2)
  const round = (n) => n.toFixed(2)

  function quad(p, r) {
    let d = ''
    for (let i = 0; i < 4; i++) {
      const c = p[i], prev = p[(i + 3) % 4], next = p[(i + 1) % 4]
      const inL = Math.hypot(c[0] - prev[0], c[1] - prev[1])
      const outL = Math.hypot(next[0] - c[0], next[1] - c[1])
      const r1 = Math.min(r, inL / 2), r2 = Math.min(r, outL / 2)
      d += (i ? 'L' : 'M') + round(c[0] + (prev[0] - c[0]) * r1 / inL) + ' ' + round(c[1] + (prev[1] - c[1]) * r1 / inL)
      d += 'Q' + round(c[0]) + ' ' + round(c[1]) + ' ' + round(c[0] + (next[0] - c[0]) * r2 / outL) + ' ' + round(c[1] + (next[1] - c[1]) * r2 / outL)
    }
    return 'path("' + d + 'Z")'
  }

  const els = list.map((item, i) => {
    const card = document.createElement('div')
    card.className = 'sc-card'
    card.tabIndex = 0
    card.setAttribute('role', 'button')
    card.setAttribute('aria-label', `查看「${item.name}」的介绍`)
    card.innerHTML = `<img src="${item.img}" alt="${item.name}" draggable="false"><span class="sc-label">${item.name}</span><span class="sc-hint" aria-hidden="true">介绍</span>`
    card.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault()
        open(list[i])
      }
    })
    el.appendChild(card)
    return card
  })

  let unit = 1, cxu = 720, cyu = 200, width = 0
  let shift = 0, vel = 0, dragging = false, lastX = 0, samples = []
  let raf = 0, last = performance.now()
  let down = null

  function layout() {
    width = el.clientWidth
    if (window.innerWidth <= 820) {
      unit = width / 640
      cxu = 320
      el.style.height = '250px'
      cyu = 125 / unit
    } else {
      unit = width / 1440
      cxu = 720
      cyu = 200
      el.style.height = 400 * unit + 'px'
    }
  }

  function render() {
    const u = unit
    for (let i = 0; i < els.length; i++) {
      let t = (i * PITCH + shift) % PERIOD
      if (t < 0) t += PERIOD
      if (t > PERIOD / 2) t -= PERIOD
      const off = push(t)
      const d = Math.abs(off) / 706
      const w = 170 + 48 * d * d
      const xL = cxu + off - w / 2
      const xR = xL + w
      const el = els[i]
      if (xR * u < -4 || xL * u > width + 4) {
        el.style.display = 'none'
        continue
      }
      el.style.display = 'block'
      const qL = Math.abs(xL - cxu) / 706
      const qR = Math.abs(xR - cxu) / 706
      const hL = 280 + 92 * Math.pow(qL, 2.6)
      const hR = 280 + 92 * Math.pow(qR, 2.6)
      const cy = cyu - 12 * d * d
      const top = cy - Math.max(hL, hR) / 2
      const W = w * u, H = Math.max(hL, hR) * u
      const s = el.style
      s.transform = 'translate(' + round(xL * u) + 'px,' + round(top * u) + 'px)'
      s.width = round(W) + 'px'
      s.height = round(H) + 'px'
      s.clipPath = quad([[0, (cy - hL / 2 - top) * u], [W, (cy - hR / 2 - top) * u], [W, (cy + hR / 2 - top) * u], [0, (cy + hL / 2 - top) * u]], 15 * u)
      const bottom = Math.min(cy + hL / 2, cy + hR / 2)
      el.children[1].style.transform = 'translate(' + round(14 * u) + 'px,' + round((bottom - 14 - 30) * u - top * u) + 'px)'
      el.children[2].style.transform = 'translate(' + round(W - 14 * u - 52 * u) + 'px,' + round((bottom - 14 - 30) * u - top * u) + 'px)'
    }
  }

  function tick(now) {
    let dt = (now - last) / 1000
    last = now
    if (!(dt > 0)) dt = 0
    if (dt > 0.1) dt = 0.1
    if (!dragging) {
      shift += (vel + (reduced ? 0 : -40)) * dt
      if (Math.abs(vel) > 4) vel *= Math.pow(0.05, dt)
      else vel = 0
      shift = ((shift % PERIOD) + PERIOD) % PERIOD
    }
    render()
    raf = requestAnimationFrame(tick)
  }

  function onDown(e) {
    if (e.pointerType === 'mouse' && e.button !== 0) return
    dragging = true
    vel = 0
    lastX = e.clientX
    samples = [{ t: performance.now(), x: e.clientX }]
    const card = e.target.closest('.sc-card')
    down = card ? { el: card, x: e.clientX, y: e.clientY, t: performance.now() } : null
    el.classList.add('grabbing')
    try { el.setPointerCapture(e.pointerId) } catch (err) { /* ignore */ }
  }
  function onMove(e) {
    if (!dragging) return
    shift += (e.clientX - lastX) / unit
    lastX = e.clientX
    const t = performance.now()
    samples.push({ t, x: e.clientX })
    while (samples.length > 2 && t - samples[0].t > 120) samples.shift()
    if (down && Math.hypot(e.clientX - down.x, e.clientY - down.y) > 6) down = null
  }
  function onUp(e) {
    if (!dragging) return
    dragging = false
    el.classList.remove('grabbing')
    // 没有拖动距离、按下时间很短，就当作一次点击
    if (down && e.type === 'pointerup' && performance.now() - down.t < 600) {
      const idx = els.indexOf(down.el)
      down = null
      if (idx > -1) open(list[idx])
      return
    }
    down = null
    const a = samples[0], b = samples[samples.length - 1]
    const dt = (b.t - a.t) / 1000
    vel = dt > 0.02 ? Math.max(-4000, Math.min(4000, (b.x - a.x) / unit / dt)) : 0
  }

  function onKey(e) {
    if (e.key === 'Escape') close()
  }

  layout()
  render()
  raf = requestAnimationFrame(tick)
  el.addEventListener('pointerdown', onDown)
  el.addEventListener('pointermove', onMove)
  el.addEventListener('pointerup', onUp)
  el.addEventListener('pointercancel', onUp)
  window.addEventListener('resize', layout)
  document.addEventListener('keydown', onKey)
  return () => {
    cancelAnimationFrame(raf)
    window.removeEventListener('resize', layout)
    document.removeEventListener('keydown', onKey)
    el.removeEventListener('pointerdown', onDown)
    el.removeEventListener('pointermove', onMove)
    el.removeEventListener('pointerup', onUp)
    el.removeEventListener('pointercancel', onUp)
  }
}

onMounted(() => {
  if (band.value) stop = mount(band.value)
})
onBeforeUnmount(() => {
  if (stop) stop()
})
</script>

<template>
  <div class="showcase">
    <span class="showcase-note n1">左右拖动 · 点卡片看介绍</span>
    <span class="showcase-note n2">它认识这 6 类文具</span>
    <svg class="doodle d-tick" viewBox="0 0 40 26" aria-hidden="true"><path d="M2 30C7 21 13 12 21 1M14 32C19 23 25 13 34 2"/></svg>
    <svg class="doodle d-elev" viewBox="0 0 130 70" aria-hidden="true"><path d="M4 6C52 2 112 8 118 30C123 47 106 60 88 66"/><path d="M95 54 87 67 102 70"/></svg>
    <div ref="band" class="showcase-band"></div>

    <Teleport to="body">
      <div v-if="opened" class="sc-overlay" @click.self="close">
        <div class="sc-modal" role="dialog" aria-modal="true" tabindex="-1" @keydown.esc="close">
          <button type="button" class="sc-close" aria-label="关闭" @click="close">×</button>
          <img class="sc-modal-img" :src="opened.img" :alt="opened.name" />
          <div class="sc-modal-body">
            <span class="sc-tag">{{ opened.tag }}</span>
            <h2>{{ opened.name }}</h2>
            <p class="sc-intro">{{ opened.intro }}</p>
            <h3>常见种类</h3>
            <div class="sc-kinds">
              <span v-for="k in opened.kinds" :key="k" class="stat-chip">{{ k }}</span>
            </div>
            <h3>识别小提示</h3>
            <p class="sc-tip">{{ opened.tip }}</p>
            <slot name="actions" :item="opened">
              <button type="button" class="btn" @click="close">知道了</button>
            </slot>
          </div>
        </div>
      </div>
    </Teleport>
  </div>
</template>
