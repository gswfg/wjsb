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

function pickInput() {
  fileInput.value?.click()
}

function onFileChange(event) {
  const f = event.target.files?.[0]
  if (f) applyFile(f)
  event.target.value = ''
}

function applyFile(f) {
  file.value = f
  imageData.value = ''
  result.value = null
  previewUrl.value = URL.createObjectURL(f)
}

async function startCamera() {
  message.value = ''
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: true })
    videoOn.value = true
    await nextTick()
    videoRef.value.srcObject = stream
    await videoRef.value.play()
  } catch (e) {
    message.value = '无法打开摄像头：' + (e.message || e)
    stopCamera()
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
    message.value = '摄像头还没有画面'
    return
  }
  const canvas = document.createElement('canvas')
  canvas.width = video.videoWidth
  canvas.height = video.videoHeight
  canvas.getContext('2d').drawImage(video, 0, 0)
  imageData.value = canvas.toDataURL('image/jpeg', 0.92)
  previewUrl.value = imageData.value
  file.value = null
  result.value = null
  stopCamera()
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

onBeforeUnmount(stopCamera)
</script>

<template>
  <section>
    <div class="hero">
      <h1>文具图像识别</h1>
      <p>上传图片或拍照，系统自动判断它属于哪类文具</p>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2>上传图片</h2>
        <input ref="fileInput" class="hidden" type="file" accept="image/*" @change="onFileChange" />
        <div class="upload-box" @click="pickInput">
          <img v-if="previewUrl" :src="previewUrl" class="preview" alt="预览" />
          <p v-else class="muted">点击选择图片</p>
        </div>
        <video v-show="videoOn" ref="videoRef" class="preview" autoplay playsinline muted></video>
        <div class="btn-row" style="margin-top: 12px">
          <button class="btn" @click="pickInput">选择图片</button>
          <button v-if="!videoOn" class="btn" @click="startCamera">打开摄像头</button>
          <button v-if="videoOn" class="btn" @click="capture">拍照</button>
          <button v-if="videoOn" class="btn" @click="stopCamera">关闭摄像头</button>
        </div>
        <label class="inline-label" style="margin-top: 12px">
          预测模式
          <select v-model="mode" :disabled="loadingModels">
            <option v-for="(label, key) in modes" :key="key" :value="key">{{ label }}</option>
          </select>
        </label>
        <button class="btn primary block" :disabled="predicting" @click="predict">
          {{ predicting ? '识别中...' : '开始识别' }}
        </button>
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
