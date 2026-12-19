<script setup>
import { computed, nextTick, onBeforeUnmount, onMounted, ref } from 'vue'
import { api } from '../store'

const MAX_FILES = 30

const modes = ref({})
const mode = ref('')
const message = ref('')
const loadingModels = ref(true)
const predicting = ref(false)
const progress = ref({ done: 0, total: 0 })
const items = ref([])
const activeId = ref(null)
const recent = ref([])
const fileInput = ref(null)
const videoRef = ref(null)
const videoOn = ref(false)
const cameraStarting = ref(false)
let stream = null
let uid = 0

const activeItem = computed(
  () => items.value.find((it) => it.id === activeId.value) || items.value[0] || null
)
const activeIndex = computed(() => {
  if (!activeItem.value) return -1
  return items.value.findIndex((it) => it.id === activeItem.value.id)
})
const doneCount = computed(() => items.value.filter((it) => it.result).length)
const errorCount = computed(() => items.value.filter((it) => it.error).length)
const summary = computed(() => {
  const stats = new Map()
  items.value.forEach((it) => {
    if (it.result) stats.set(it.result.class, (stats.get(it.result.class) || 0) + 1)
  })
  return [...stats.entries()].map(([name, count]) => ({ name, count }))
})
const predictButtonText = computed(() => {
  if (predicting.value) return `识别中 ${progress.value.done}/${progress.value.total}...`
  if (items.value.length > 1) return `开始识别（${items.value.length} 张）`
  return '开始识别'
})

async function loadModels() {
  loadingModels.value = true
  try {
    const res = await api.get('/api/models')
    modes.value = res.data.modes
    mode.value = res.data.default_mode
  } catch (e) {
    message.value = e.response?.data?.detail || e.message
  } finally {
    loadingModels.value = false
  }
}

async function loadRecent() {
  try {
    const res = await api.get('/api/records', { params: { page: 1, per_page: 6 } })
    recent.value = res.data.items
  } catch (e) {
    // 最近记录加载失败不影响识别
  }
}

function releaseItem(it) {
  if (it.previewUrl && it.previewUrl.startsWith('blob:')) {
    URL.revokeObjectURL(it.previewUrl)
  }
}

function createItem({ file, dataUrl, name, previewUrl }) {
  return {
    id: ++uid,
    file: file || null,
    dataUrl: dataUrl || '',
    previewUrl: previewUrl || dataUrl || '',
    name: name || '图片',
    status: 'pending',
    result: null,
    error: ''
  }
}

function addItems(list) {
  if (!list.length) return
  const added = list.map((x) => createItem(x))
  items.value.push(...added)
  activeId.value = added[0].id
}

function pickInput() {
  if (predicting.value || cameraStarting.value) return
  fileInput.value?.click()
}

function onFileChange(event) {
  const files = Array.from(event.target.files || [])
  event.target.value = ''
  applyFiles(files)
}

function applyFiles(files) {
  stopCamera()
  const images = files.filter((f) => !f.type || f.type.startsWith('image/'))
  if (!images.length) {
    message.value = '请选择图片文件（jpg / png 等）'
    return
  }
  const room = MAX_FILES - items.value.length
  if (room <= 0) {
    message.value = `最多保留 ${MAX_FILES} 张图片，请先移除部分图片`
    return
  }
  let accepted = images
  if (accepted.length > room) {
    accepted = accepted.slice(0, room)
    message.value = `一次最多识别 ${MAX_FILES} 张，已保留前 ${MAX_FILES} 张`
  } else {
    message.value = ''
  }
  addItems(
    accepted.map((f) => ({
      file: f,
      previewUrl: URL.createObjectURL(f),
      name: f.name || '图片'
    }))
  )
}

function removeItem(id) {
  if (predicting.value) return
  const idx = items.value.findIndex((it) => it.id === id)
  if (idx === -1) return
  const [removed] = items.value.splice(idx, 1)
  releaseItem(removed)
  if (activeId.value === id) {
    const next = items.value[idx] || items.value[idx - 1] || null
    activeId.value = next ? next.id : null
  }
}

function clearItems() {
  if (predicting.value) return
  items.value.forEach(releaseItem)
  items.value = []
  activeId.value = null
  message.value = ''
  progress.value = { done: 0, total: 0 }
}

async function startCamera() {
  if (cameraStarting.value || videoOn.value) return
  message.value = ''
  stopCamera()
  cameraStarting.value = true
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: true })
    videoOn.value = true
    await nextTick()
    videoRef.value.srcObject = stream
    await videoRef.value.play()
  } catch (e) {
    message.value = '无法打开摄像头：' + (e.message || e)
    stopCamera()
  } finally {
    cameraStarting.value = false
  }
}

function stopCamera() {
  if (stream) {
    stream.getTracks().forEach((t) => t.stop())
    stream = null
  }
  if (videoRef.value) videoRef.value.srcObject = null
  videoOn.value = false
}

function capture() {
  const video = videoRef.value
  if (!video || !video.videoWidth) {
    message.value = '摄像头还没有画面，请稍候再试'
    return
  }
  if (items.value.length >= MAX_FILES) {
    message.value = `最多保留 ${MAX_FILES} 张图片，请先移除部分图片`
    return
  }
  const canvas = document.createElement('canvas')
  canvas.width = video.videoWidth
  canvas.height = video.videoHeight
  canvas.getContext('2d').drawImage(video, 0, 0)
  const dataUrl = canvas.toDataURL('image/jpeg', 0.92)
  stopCamera()
  message.value = ''
  const stamp = new Date().toLocaleTimeString('zh-CN', { hour12: false })
  addItems([{ dataUrl, name: `拍照 ${stamp}` }])
}

async function predict() {
  if (videoOn.value) {
    message.value = '请先点击「拍照」再开始识别'
    return
  }
  if (!items.value.length) {
    message.value = '请先选择图片或拍照'
    return
  }
  if (predicting.value) return
  const runMode = mode.value
  const targets = items.value.filter((it) => !it.result || it.result.mode !== runMode)
  if (!targets.length) {
    message.value = '全部图片已按当前模式识别完成'
    return
  }
  predicting.value = true
  message.value = ''
  progress.value = { done: 0, total: targets.length }
  let failed = 0
  for (const it of targets) {
    it.status = 'predicting'
    it.result = null
    it.error = ''
    const fd = new FormData()
    fd.append('mode', runMode)
    if (it.file) fd.append('image', it.file)
    else fd.append('image_data', it.dataUrl)
    try {
      const res = await api.post('/api/predict', fd)
      it.result = res.data
      it.status = 'done'
    } catch (e) {
      it.error = e.response?.data?.detail || e.message || '识别失败'
      it.status = 'error'
      failed += 1
    }
    progress.value.done += 1
  }
  await loadRecent()
  predicting.value = false
  if (failed) {
    message.value = `${targets.length} 张中有 ${failed} 张识别失败，可再次点击「开始识别」重试`
  }
}

const showcase = ref(null)
let stopShowcase = null

const SHOWCASE = [
  { name: '本子', img: '/showcase/benzi.jpg' },
  { name: '橡皮', img: '/showcase/xiangpi.jpg' },
  { name: '杯子', img: '/showcase/beizi.jpg' },
  { name: '尺子', img: '/showcase/chizi.jpg' },
  { name: '订书机', img: '/showcase/dingshuji.jpg' },
  { name: '笔', img: '/showcase/bi.jpg' }
]

// 弧形卡片轮播：卡片按离画面中心的距离变高、外扩，像圆柱内侧
function mountShowcase(band) {
  const PITCH = 196
  const list = [...SHOWCASE, ...SHOWCASE]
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

  const els = list.map((item) => {
    const el = document.createElement('div')
    el.className = 'sc-card'
    el.innerHTML = `<img src="${item.img}" alt="${item.name}" draggable="false"><span class="sc-label">${item.name}</span>`
    band.appendChild(el)
    return el
  })

  let unit = 1, cxu = 720, cyu = 200, width = 0
  let shift = 0, vel = 0, dragging = false, lastX = 0, samples = []
  let raf = 0, last = performance.now()

  function layout() {
    width = band.clientWidth
    if (window.innerWidth <= 820) {
      unit = width / 640
      cxu = 320
      band.style.height = '250px'
      cyu = 125 / unit
    } else {
      unit = width / 1440
      cxu = 720
      cyu = 200
      band.style.height = 400 * unit + 'px'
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
      el.lastElementChild.style.transform = 'translate(' + round(14 * u) + 'px,' + round((bottom - 14 - 30) * u - top * u) + 'px)'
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
    band.classList.add('grabbing')
    try { band.setPointerCapture(e.pointerId) } catch (err) { /* ignore */ }
  }
  function onMove(e) {
    if (!dragging) return
    shift += (e.clientX - lastX) / unit
    lastX = e.clientX
    const t = performance.now()
    samples.push({ t, x: e.clientX })
    while (samples.length > 2 && t - samples[0].t > 120) samples.shift()
  }
  function onUp() {
    if (!dragging) return
    dragging = false
    band.classList.remove('grabbing')
    const a = samples[0], b = samples[samples.length - 1]
    const dt = (b.t - a.t) / 1000
    vel = dt > 0.02 ? Math.max(-4000, Math.min(4000, (b.x - a.x) / unit / dt)) : 0
  }

  layout()
  render()
  raf = requestAnimationFrame(tick)
  band.addEventListener('pointerdown', onDown)
  band.addEventListener('pointermove', onMove)
  band.addEventListener('pointerup', onUp)
  band.addEventListener('pointercancel', onUp)
  window.addEventListener('resize', layout)
  return () => {
    cancelAnimationFrame(raf)
    window.removeEventListener('resize', layout)
    band.removeEventListener('pointerdown', onDown)
    band.removeEventListener('pointermove', onMove)
    band.removeEventListener('pointerup', onUp)
    band.removeEventListener('pointercancel', onUp)
  }
}

onMounted(() => {
  loadModels()
  loadRecent()
  if (showcase.value) stopShowcase = mountShowcase(showcase.value)
})

onBeforeUnmount(() => {
  if (stopShowcase) stopShowcase()
  stopCamera()
  items.value.forEach(releaseItem)
})
</script>

<template>
  <section>
    <div class="hero">
      <span class="hero-badge">6 类文具 · 10 种识别模型</span>
      <h1><span>一眼认出</span><span>桌上的每件文具</span></h1>
      <p>上传、多选或拍照，模型即刻判断它属于哪类文具，并给出置信度与各类别概率。</p>
    </div>

    <div class="showcase">
      <span class="showcase-note n1">左右拖动看看 →</span>
      <span class="showcase-note n2">← 它认识这 6 类</span>
      <svg class="doodle d-tick" viewBox="0 0 40 26" aria-hidden="true"><path d="M2 30C7 21 13 12 21 1M14 32C19 23 25 13 34 2"/></svg>
      <svg class="doodle d-elev" viewBox="0 0 130 70" aria-hidden="true"><path d="M4 6C52 2 112 8 118 30C123 47 106 60 88 66"/><path d="M95 54 87 67 102 70"/></svg>
      <div ref="showcase" class="showcase-band"></div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2>上传图片 / 拍照</h2>
        <input ref="fileInput" class="hidden" type="file" accept="image/*" multiple @change="onFileChange" />
        <div class="stage">
          <video v-show="videoOn" ref="videoRef" class="stage-media" autoplay playsinline muted></video>
          <img v-if="!videoOn && activeItem" :src="activeItem.previewUrl" class="stage-media" alt="预览" />
          <button
            v-if="!videoOn && !activeItem"
            type="button"
            class="stage-empty"
            :disabled="cameraStarting"
            @click="pickInput"
          >
            <span class="stage-empty-icon">{{ cameraStarting ? '…' : '＋' }}</span>
            <span>{{ cameraStarting ? '正在打开摄像头...' : '点击选择图片（可多选），或打开摄像头拍照' }}</span>
          </button>
          <span v-if="videoOn" class="stage-badge">实时预览</span>
          <template v-else-if="activeItem">
            <span class="stage-badge">预览 {{ activeIndex + 1 }} / {{ items.length }}</span>
            <button type="button" class="stage-remove" :disabled="predicting" @click="removeItem(activeItem.id)">移除</button>
          </template>
        </div>
        <div v-if="!videoOn && items.length" class="thumb-strip">
          <div
            v-for="it in items"
            :key="it.id"
            class="thumb-cell"
            :class="{ active: activeItem && it.id === activeItem.id }"
          >
            <button type="button" class="thumb-btn" :title="it.name" @click="activeId = it.id">
              <img :src="it.previewUrl" :alt="it.name" />
            </button>
            <button
              type="button"
              class="thumb-remove"
              :disabled="predicting"
              aria-label="移除"
              @click.stop="removeItem(it.id)"
            >
              ×
            </button>
          </div>
          <button
            type="button"
            class="thumb-add"
            :disabled="predicting || items.length >= MAX_FILES"
            title="添加图片"
            @click="pickInput"
          >
            ＋
          </button>
        </div>
        <div class="btn-row" style="margin-top: 12px">
          <button class="btn" :disabled="predicting || cameraStarting" @click="pickInput">
            {{ items.length ? '添加图片' : '选择图片' }}
          </button>
          <button v-if="!videoOn" class="btn" :disabled="cameraStarting || predicting" @click="startCamera">
            {{ cameraStarting ? '正在打开...' : '打开摄像头' }}
          </button>
          <template v-else>
            <button class="btn primary" @click="capture">拍照</button>
            <button class="btn" @click="stopCamera">关闭摄像头</button>
          </template>
          <button v-if="!videoOn && items.length" class="btn danger" :disabled="predicting" @click="clearItems">
            清空
          </button>
        </div>
        <label class="inline-label" style="margin-top: 12px">
          预测模式
          <select v-model="mode" :disabled="loadingModels || predicting">
            <option v-for="(label, key) in modes" :key="key" :value="key">{{ label }}</option>
          </select>
        </label>
        <div class="cta">
          <button class="btn primary" :disabled="predicting || videoOn || !items.length" @click="predict">
            {{ predictButtonText }}
          </button>
        </div>
        <p v-if="videoOn" class="muted small" style="margin: 8px 0 0">
          先点击「拍照」，照片会加入图片列表，再开始识别
        </p>
        <p v-else-if="items.length > 1 && !predicting" class="muted small" style="margin: 8px 0 0">
          已选 {{ items.length }} 张，将按当前模式依次识别
        </p>
        <p v-if="message" class="error">{{ message }}</p>
      </div>

      <div class="card">
        <h2>识别结果</h2>
        <template v-if="items.length">
          <div class="stats-row">
            <span class="stat-chip">共 {{ items.length }} 张</span>
            <span v-if="doneCount" class="stat-chip done-chip">已识别 {{ doneCount }}</span>
            <span v-if="predicting" class="stat-chip live-chip">识别中 {{ progress.done }}/{{ progress.total }}</span>
            <span v-if="errorCount" class="stat-chip err-chip">失败 {{ errorCount }}</span>
            <span v-for="s in summary" :key="s.name" class="stat-chip cat-chip">{{ s.name }} × {{ s.count }}</span>
          </div>
          <div class="result-list">
            <div
              v-for="it in items"
              :key="it.id"
              class="result-item"
              :class="{ active: activeItem && it.id === activeItem.id }"
              @click="activeId = it.id"
            >
              <div class="result-row">
                <img :src="it.previewUrl" class="result-thumb" alt="" />
                <div class="result-body">
                  <template v-if="it.result">
                    <p class="result-line">
                      <span class="result-name">{{ it.result.class }}</span>
                      <span class="result-conf">{{ it.result.confidence }}%</span>
                    </p>
                    <p class="result-meta">{{ it.name }} · {{ it.result.mode_label }}</p>
                  </template>
                  <template v-else-if="it.status === 'predicting'">
                    <p class="result-line"><span class="muted small">识别中...</span></p>
                    <p class="result-meta">{{ it.name }}</p>
                  </template>
                  <template v-else-if="it.error">
                    <p class="error-inline">识别失败：{{ it.error }}</p>
                    <p class="result-meta">{{ it.name }}</p>
                  </template>
                  <template v-else>
                    <p class="result-line"><span class="muted small">待识别</span></p>
                    <p class="result-meta">{{ it.name }}</p>
                  </template>
                </div>
              </div>
              <div v-if="it.result && activeItem && it.id === activeItem.id" class="result-probs">
                <p class="muted small" style="margin: 0 0 4px">各类别概率</p>
                <div v-for="p in it.result.probs" :key="p.name" class="prob-row">
                  <span>{{ p.name }}</span>
                  <div class="prob-bar"><i :style="{ width: p.value + '%' }"></i></div>
                  <span>{{ p.value }}%</span>
                </div>
              </div>
            </div>
          </div>
        </template>
        <p v-else class="muted">识别结果会显示在这里</p>
      </div>
    </div>

    <div class="card">
      <h2>最近识别</h2>
      <p v-if="recent.length === 0" class="muted">暂无记录</p>
      <div class="recent-grid">
        <div v-for="item in recent" :key="item.id" class="recent-item">
          <img :src="'/uploads/' + item.image" alt="" />
          <span>{{ item.predicted }}</span>
          <span class="muted small">{{ item.confidence }}%</span>
        </div>
      </div>
    </div>
  </section>
</template>
