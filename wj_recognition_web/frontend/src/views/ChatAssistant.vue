<script setup>
import { nextTick, onMounted, ref } from 'vue'
import { api } from '../store'

const modes = ref({})
const mode = ref('')
const input = ref('')
const file = ref(null)
const previewUrl = ref('')
const sending = ref(false)
const message = ref('')
const listRef = ref(null)
const fileInput = ref(null)
const messages = ref([
  {
    role: 'assistant',
    type: 'qa',
    answer: '你好，我是文具识别聊天助手。你可以上传图片识别，也可以问我六类文具或本项目相关的问题。'
  }
])

const quickQuestions = [
  '杯子是文具吗？',
  '这个项目能识别哪些类别？',
  '用了哪些模型？',
  '怎么使用这个助手？'
]

const classes = ['订书机', '笔', '本子', '尺子', '橡皮', '杯子']
const correctOpen = ref(-1)
const correctClass = ref('')
const correctNote = ref('')
const correctBusy = ref(false)

async function openCorrect(idx) {
  correctOpen.value = idx
  correctClass.value = ''
  correctNote.value = ''
  message.value = ''
  await nextTick()
  if (listRef.value) listRef.value.scrollTop = listRef.value.scrollHeight
}

function closeCorrect() {
  correctOpen.value = -1
}

async function submitCorrect(idx, msg) {
  if (!correctClass.value) {
    message.value = '请先选择这张图实际的类别'
    return
  }
  correctBusy.value = true
  try {
    const res = await api.post('/api/chat/correct', {
      record_id: msg.record_id,
      correct_class: correctClass.value,
      note: correctNote.value
    })
    msg.correction = { class: res.data.correct_class, remembered: res.data.remembered }
    correctOpen.value = -1
    message.value = ''
  } catch (e) {
    message.value = e.response?.data?.detail || e.message
  } finally {
    correctBusy.value = false
    await nextTick()
    if (listRef.value) listRef.value.scrollTop = listRef.value.scrollHeight
  }
}

async function loadModels() {
  try {
    const res = await api.get('/api/models')
    modes.value = res.data.modes
    mode.value = res.data.default_mode
  } catch (e) {
    message.value = e.response?.data?.detail || e.message
  }
}

function pickImage() {
  fileInput.value?.click()
}

function onFileChange(event) {
  const f = event.target.files?.[0]
  if (!f) return
  file.value = f
  previewUrl.value = URL.createObjectURL(f)
  event.target.value = ''
}

function clearImage() {
  file.value = null
  previewUrl.value = ''
}

function ask(text) {
  input.value = text
  send()
}

async function send() {
  const text = input.value.trim()
  if (!text && !file.value) {
    message.value = '请输入文字或选择图片'
    return
  }
  message.value = ''
  messages.value.push({ role: 'user', text, image: previewUrl.value })
  const sendFile = file.value
  input.value = ''
  clearImage()
  sending.value = true

  const fd = new FormData()
  if (text) fd.append('message', text)
  if (sendFile) fd.append('image', sendFile)
  if (mode.value) fd.append('mode', mode.value)

  try {
    const res = await api.post('/api/chat', fd)
    messages.value.push({ role: 'assistant', ...res.data })
  } catch (e) {
    messages.value.push({
      role: 'assistant', type: 'qa', related: false, answer: '',
      message: e.response?.data?.detail || e.message
    })
  } finally {
    sending.value = false
    await nextTick()
    if (listRef.value) listRef.value.scrollTop = listRef.value.scrollHeight
  }
}

onMounted(loadModels)
</script>

<template>
  <section>
    <div class="hero">
      <h1>文具识别聊天助手</h1>
      <p>上传图片识别 6 类文具，或直接输入文字提问</p>
    </div>

    <div class="chat-layout">
      <div class="card chat-card">
        <div ref="listRef" class="chat-list">
          <div v-for="(msg, idx) in messages" :key="idx" class="chat-row" :class="msg.role">
            <div class="bubble" :class="msg.role">
              <template v-if="msg.role === 'user'">
                <img v-if="msg.image" :src="msg.image" class="chat-img" alt="图片" />
                <p v-if="msg.text" class="chat-text">{{ msg.text }}</p>
              </template>
              <template v-else>
                <template v-if="msg.type === 'recognition'">
                  <template v-if="msg.status === 'ok' && msg.items && msg.items.length">
                    <p class="chat-result">识别结果：<b>{{ msg.items[0].name }}</b>（{{ msg.items[0].note }}）</p>
                    <p v-if="msg.corrected" class="correct-applied">
                      ✓ 这张图已纠错：原模型识别为「{{ msg.original_class }}」，现已自动按「{{ msg.items[0].name }}」显示
                    </p>
                    <p class="muted small">
                      置信度 {{ msg.confidence }}% · {{ msg.mode_label }} ·
                      <span :class="msg.items[0].is_stationery ? 'tag-ok' : 'tag-warn'">
                        {{ msg.items[0].is_stationery ? '文具' : '非文具（干扰项）' }}
                      </span>
                    </p>
                    <div v-for="c in msg.classes" :key="c.name" class="prob-row">
                      <span>{{ c.name }}</span>
                      <div class="prob-bar"><i :style="{ width: c.prob + '%' }"></i></div>
                      <span>{{ c.prob }}%</span>
                    </div>
                    <div v-if="msg.record_id" class="chat-correct">
                      <p v-if="msg.correction" class="correct-done">
                        ✓ 已提交纠错：实际为「{{ msg.correction.class }}」{{ msg.correction.remembered ? '，待管理员确认后生效' : '，感谢反馈' }}
                      </p>
                      <template v-else>
                        <button type="button" class="btn small correct-trigger" @click="openCorrect(idx)">
                          识别错了？点这里纠错
                        </button>
                        <div v-if="correctOpen === idx" class="correct-form">
                          <p class="correct-label">这张图实际是：</p>
                          <div class="correct-chips">
                            <button
                              v-for="c in classes"
                              :key="c"
                              type="button"
                              class="correct-chip"
                              :class="{ active: correctClass === c }"
                              @click="correctClass = c"
                            >{{ c }}</button>
                          </div>
                          <textarea
                            v-model="correctNote"
                            rows="2"
                            maxlength="200"
                            placeholder="补充说明（选填）"
                          ></textarea>
                          <div class="correct-actions">
                            <button type="button" class="btn small primary" :disabled="correctBusy" @click="submitCorrect(idx, msg)">
                              {{ correctBusy ? '提交中...' : '提交纠错' }}
                            </button>
                            <button type="button" class="btn small" @click="closeCorrect">取消</button>
                          </div>
                        </div>
                      </template>
                    </div>
                  </template>
                  <p v-else class="chat-text">{{ msg.message || '无法识别' }}</p>
                </template>
                <template v-else>
                  <p v-if="msg.answer" class="chat-text">{{ msg.answer }}</p>
                  <p v-else class="chat-text muted">{{ msg.message }}</p>
                </template>
              </template>
            </div>
          </div>
        </div>

        <div v-if="previewUrl" class="chat-preview">
          <img :src="previewUrl" alt="待发送图片" />
          <button class="btn small" @click="clearImage">移除图片</button>
          <span class="muted small">图片将用当前预测模式识别</span>
        </div>
        <p v-if="message" class="error">{{ message }}</p>

        <form class="chat-input-row" @submit.prevent="send">
          <input ref="fileInput" class="hidden" type="file" accept="image/*" @change="onFileChange" />
          <button type="button" class="btn" @click="pickImage">📎 图片</button>
          <select v-model="mode" title="预测模式">
            <option v-for="(label, key) in modes" :key="key" :value="key">{{ label }}</option>
          </select>
          <input v-model="input" class="chat-input" placeholder="输入文字，或先选择图片…" />
          <button type="submit" class="btn primary" :disabled="sending">
            {{ sending ? '发送中...' : '发送' }}
          </button>
        </form>
      </div>

      <div class="card chat-side">
        <h3>可以这样问</h3>
        <button v-for="q in quickQuestions" :key="q" class="quick-btn" @click="ask(q)">{{ q }}</button>
        <p class="muted small">
          支持 6 类：订书机、笔、本子、尺子、橡皮、杯子（杯子为非文具干扰项）。
        </p>
      </div>
    </div>
  </section>
</template>
