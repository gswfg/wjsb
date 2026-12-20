<script setup>
import { computed, nextTick, onBeforeUnmount, onMounted, ref } from 'vue'
import { api } from '../store'
import ShowcaseCarousel from '../components/ShowcaseCarousel.vue'

const MAX_FILES = 30
const CLASSES = ['订书机', '笔', '本子', '尺子', '橡皮', '杯子']
const uploadCard = ref(null)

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
    error: '',
    correctOpen: false,
    correctClass: '',
    correctNote: '',
    correctBusy: false,
    correction: null,
    correctError: ''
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
    it.correction = null
    it.correctOpen = false
    it.correctError = ''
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

// ---------- 结果卡片内就地纠错 ----------
function openCorrect(it) {
  it.correctOpen = true
  it.correctClass = ''
  it.correctNote = ''
  it.correctError = ''
}

function closeCorrect(it) {
  it.correctOpen = false
  it.correctError = ''
}

async function submitCorrect(it) {
  if (!it.correctClass) {
    it.correctError = '请先选择这张图实际的类别'
    return
  }
  if (!it.result?.id) return
  it.correctBusy = true
  it.correctError = ''
  try {
    const res = await api.post('/api/predict/correct', {
      record_id: it.result.id,
      correct_class: it.correctClass,
      note: it.correctNote
    })
    it.correction = { class: res.data.correct_class, remembered: res.data.remembered }
    it.correctOpen = false
  } catch (e) {
    it.correctError = e.response?.data?.detail || e.message
  } finally {
    it.correctBusy = false
  }
}

// 从类别介绍点「去识别」：关闭弹窗并滚到上传区
function goIdentify() {
  document.querySelector('.sc-overlay .sc-close')?.click()
  uploadCard.value?.scrollIntoView({ behavior: 'smooth', block: 'start' })
}

onMounted(() => {
  loadModels()
  loadRecent()
})

onBeforeUnmount(() => {
  stopCamera()
  items.value.forEach(releaseItem)
})
</script>

<template>
  <section>
    <div class="hero">
      <span class="hero-badge">6 类文具 · 10 种识别模型 · 文具商城</span>
      <h1><span>一眼认出</span><span>桌上的每件文具</span></h1>
      <p>上传、多选或拍照，模型即刻判断它属于哪类文具，并给出置信度与各类别概率。</p>
    </div>

    <ShowcaseCarousel>
      <template #actions="{ item }">
        <button type="button" class="btn" @click="goIdentify(item)">去识别这类文具</button>
        <router-link class="btn primary" :to="{ path: '/shop', query: { category: item.name } }">去商城看看</router-link>
      </template>
    </ShowcaseCarousel>

    <div class="grid-2">
      <div ref="uploadCard" class="card">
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
                    <p v-if="it.result.corrected" class="result-corrected">
                      已纠错：原「{{ it.result.original_class }}」→ 现「{{ it.result.class }}」
                    </p>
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
                <div class="result-feedback">
                  <p v-if="it.correction" class="correct-done">
                    ✓ 已提交纠错：实际为「{{ it.correction.class }}」{{ it.correction.remembered ? '，待管理员确认后生效' : '，感谢反馈' }}
                  </p>
                  <template v-else>
                    <button
                      v-if="!it.correctOpen"
                      type="button"
                      class="btn small correct-trigger"
                      @click="openCorrect(it)"
                    >识别错了？点这里纠错</button>
                    <div v-if="it.correctOpen" class="correct-form">
                      <p class="correct-label">这张图实际是：</p>
                      <div class="correct-chips">
                        <button
                          v-for="c in CLASSES"
                          :key="c"
                          type="button"
                          class="correct-chip"
                          :class="{ active: it.correctClass === c }"
                          @click="it.correctClass = c"
                        >{{ c }}</button>
                      </div>
                      <textarea
                        v-model="it.correctNote"
                        rows="2"
                        maxlength="200"
                        placeholder="补充说明（选填），如：这是订书机，模型误判成了橡皮"
                      ></textarea>
                      <p v-if="it.correctError" class="error" style="margin: 4px 0 0">{{ it.correctError }}</p>
                      <div class="correct-actions">
                        <button
                          type="button"
                          class="btn small primary"
                          :disabled="it.correctBusy"
                          @click="submitCorrect(it)"
                        >{{ it.correctBusy ? '提交中...' : '提交纠错' }}</button>
                        <button type="button" class="btn small" :disabled="it.correctBusy" @click="closeCorrect(it)">取消</button>
                      </div>
                      <p class="correct-hint">提交后写入反馈与操作日志；管理员确认后，这张图（或相似图）下次识别会自动套用正确类别。</p>
                    </div>
                  </template>
                </div>
                <router-link class="shop-link" :to="{ path: '/shop', query: { category: it.result.class } }">识别出的是「{{ it.result.class }}」，去商城看看同类文具 →</router-link>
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
