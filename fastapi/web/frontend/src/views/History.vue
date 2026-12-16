<script setup>
import { onMounted, ref } from 'vue'
import { api } from '../store'

const items = ref([])
const stats = ref([])
const page = ref(1)
const pages = ref(1)
const total = ref(0)
const message = ref('')

async function load() {
  message.value = ''
  try {
    const res = await api.get('/api/records', { params: { page: page.value, per_page: 8 } })
    items.value = res.data.items
    stats.value = res.data.stats
    pages.value = res.data.pages
    total.value = res.data.total
  } catch (e) {
    message.value = e.response?.data?.detail || e.message
  }
}

function go(p) {
  if (p < 1 || p > pages.value) return
  page.value = p
  load()
}

async function remove(id) {
  if (!window.confirm('确定删除这条记录吗？')) return
  try {
    await api.delete(`/api/records/${id}`)
    await load()
  } catch (e) {
    message.value = e.response?.data?.detail || e.message
  }
}

onMounted(load)
</script>

<template>
  <section class="card">
    <h2>识别历史 <span class="muted small">共 {{ total }} 条</span></h2>
    <p v-if="message" class="error">{{ message }}</p>
    <div v-if="stats.length" class="stats-row">
      <div v-for="s in stats" :key="s.predicted" class="stat-chip">{{ s.predicted }} <b>{{ s.c }}</b></div>
    </div>
    <table>
      <thead>
        <tr><th>图片</th><th>类别</th><th>置信度</th><th>模式</th><th>时间</th><th>操作</th></tr>
      </thead>
      <tbody>
        <tr v-for="item in items" :key="item.id">
          <td><img :src="'/uploads/' + item.image" class="thumb" alt="" /></td>
          <td>{{ item.predicted }}</td>
          <td>{{ item.confidence }}%</td>
          <td>{{ item.mode_label }}</td>
          <td>{{ item.created_at }}</td>
          <td><button class="btn small danger" @click="remove(item.id)">删除</button></td>
        </tr>
        <tr v-if="items.length === 0"><td colspan="6" class="muted center">暂无记录</td></tr>
      </tbody>
    </table>
    <div v-if="pages > 1" class="pager">
      <button class="btn small" :disabled="page <= 1" @click="go(page - 1)">上一页</button>
      <span>{{ page }} / {{ pages }}</span>
      <button class="btn small" :disabled="page >= pages" @click="go(page + 1)">下一页</button>
    </div>
  </section>
</template>
