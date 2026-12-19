<script setup>
import { nextTick, onBeforeUnmount, onMounted, ref } from 'vue'
import { api } from '../store'

const modes = ref({})
const mode = ref('')
const message = ref('')
const loadingModels = ref(true)
const file = ref(null)
const imageData = ref('')
const previewUrl = ref('')
const predicting = ref(false)
const result = ref(null)
const recent = ref([])
const fileInput = ref(null)
const videoRef = ref(null)
const videoOn = ref(false)
const cameraStarting = ref(false)
let stream = null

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

function clearPreview() {
  if (previewUrl.value && previewUrl.value.startsWith('blob:')) {
    URL.revokeObjectURL(previewUrl.value)
  }
  file.value = null
  imageData.value = ''
  previewUrl.value = ''
}

function pickInput() {
  fileInput.value?.click()
}

function onFileChange(event) {
  const f = event.target.files?.[0]
  if (f) applyFile(f)
  event.target.value = ''
}

function applyFile(f) {
  stopCamera()
  clearPreview()
  result.value = null
  message.value = ''
  file.value = f
  previewUrl.value = URL.createObjectURL(f)
}

async function startCamera() {
  if (cameraStarting.value || videoOn.value) return
  message.value = ''
  // 打开摄像头前清掉上一次的图片和结果，避免旧图与实时画面叠在一起
  stopCamera()
  clearPreview()
  result.value = null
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
  const canvas = document.createElement('canvas')
  canvas.width = video.videoWidth
  canvas.height = video.videoHeight
  canvas.getContext('2d').drawImage(video, 0, 0)
  const dataUrl = canvas.toDataURL('image/jpeg', 0.92)
  stopCamera()
  clearPreview()
  imageData.value = dataUrl
  previewUrl.value = dataUrl
  result.value = null
  message.value = ''
}

async function predict() {
  if (!file.value && !imageData.value) {
    message.value = '请先选择图片或拍照'
    return
  }
  predicting.value = true
  message.value = ''
  result.value = null
  const fd = new FormData()
  fd.append('mode', mode.value)
  if (file.value) fd.append('image', file.value)
  else fd.append('image_data', imageData.value)
  try {
    const res = await api.post('/api/predict', fd)
    result.value = res.data
    await loadRecent()
  } catch (e) {
    message.value = e.response?.data?.detail || e.message
  } finally {
    predicting.value = false
  }
}

onMounted(() => {
  loadModels()
  loadRecent()
})

onBeforeUnmount(() => {
  stopCamera()
  clearPreview()
})
</script>

<template>
  <section>
    <div class="hero">
      <h1>文具图像识别</h1>
      <p>上传图片或拍照，系统自动判断它属于哪类文具</p>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2>上传图片 / 拍照</h2>
        <input ref="fileInput" class="hidden" type="file" accept="image/*" @change="onFileChange" />
        <div class="stage">
          <video v-show="videoOn" ref="videoRef" class="stage-media" autoplay playsinline muted></video>
          <img v-if="!videoOn && previewUrl" :src="previewUrl" class="stage-media" alt="预览" />
          <button v-if="!videoOn && !previewUrl" type="button" class="stage-empty" :disabled="cameraStarting" @click="pickInput">
            <span class="stage-empty-icon">{{ cameraStarting ? '…' : '＋' }}</span>
            <span>{{ cameraStarting ? '正在打开摄像头...' : '点击选择图片，或打开摄像头拍照' }}</span>
          </button>
          <span v-if="videoOn" class="stage-badge">实时预览</span>
        </div>
        <div class="btn-row" style="margin-top: 12px">
          <button class="btn" @click="pickInput">选择图片</button>
          <button v-if="!videoOn" class="btn" :disabled="cameraStarting" @click="startCamera">
            {{ cameraStarting ? '正在打开...' : '打开摄像头' }}
          </button>
          <template v-else>
            <button class="btn primary" @click="capture">拍照</button>
            <button class="btn" @click="stopCamera">关闭摄像头</button>
          </template>
        </div>
        <label class="inline-label" style="margin-top: 12px">
          预测模式
          <select v-model="mode" :disabled="loadingModels">
            <option v-for="(label, key) in modes" :key="key" :value="key">{{ label }}</option>
          </select>
        </label>
        <button class="btn primary block" :disabled="predicting || videoOn" @click="predict">
          {{ predicting ? '识别中...' : '开始识别' }}
        </button>
        <p v-if="videoOn" class="muted small" style="margin: 8px 0 0">先点击「拍照」，再开始识别</p>
        <p v-if="message" class="error">{{ message }}</p>
      </div>

      <div class="card">
        <h2>识别结果</h2>
        <div v-if="result">
          <p class="result-class">{{ result.class }} <span class="confidence">{{ result.confidence }}%</span></p>
          <p class="muted small">{{ result.mode_label }}</p>
          <div v-for="p in result.probs" :key="p.name" class="prob-row">
            <span>{{ p.name }}</span>
            <div class="prob-bar"><i :style="{ width: p.value + '%' }"></i></div>
            <span>{{ p.value }}%</span>
          </div>
        </div>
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
