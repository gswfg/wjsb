<script setup>
import { onMounted, ref } from 'vue'
import { api } from '../store'

const items = ref([])
const content = ref('')
const message = ref('')
const okMessage = ref('')

async function load() {
  try {
    items.value = (await api.get('/api/feedback')).data
  } catch (e) {
    message.value = e.response?.data?.detail || e.message
  }
}

async function submit() {
  message.value = ''
  okMessage.value = ''
  if (content.value.trim().length < 2) {
    message.value = '请填写反馈内容'
    return
  }
  try {
    const res = await api.post('/api/feedback', { content: content.value })
    okMessage.value = res.data.message || '反馈已提交'
    content.value = ''
    await load()
  } catch (e) {
    message.value = e.response?.data?.detail || e.message
  }
}

onMounted(load)
</script>

<template>
  <section class="card">
    <h2>意见反馈</h2>
    <form class="form-stack" @submit.prevent="submit">
      <label>反馈内容<textarea v-model="content" rows="4" placeholder="说说你的建议或遇到的问题"></textarea></label>
      <p v-if="message" class="error">{{ message }}</p>
      <p v-if="okMessage" class="ok">{{ okMessage }}</p>
      <button class="btn primary">提交反馈</button>
    </form>
  </section>

  <section class="card">
    <h2>我的反馈</h2>
    <p v-if="items.length === 0" class="muted">暂无反馈</p>
    <div v-for="item in items" :key="item.id" class="feedback-item">
      <div>
        <p style="margin: 0 0 4px">{{ item.content }}</p>
        <span class="muted small">{{ item.created_at }}</span>
      </div>
      <span class="badge" :class="{ done: item.status === '已处理' }">{{ item.status }}</span>
    </div>
  </section>
</template>
