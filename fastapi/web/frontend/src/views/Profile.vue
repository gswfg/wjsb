<script setup>
import { onMounted, reactive, ref } from 'vue'
import { api } from '../store'

const profile = ref(null)
const form = reactive({ old_password: '', new_password: '', confirm: '' })
const message = ref('')
const okMessage = ref('')

async function load() {
  try {
    const res = await api.get('/api/profile')
    profile.value = res.data
  } catch (e) {
    message.value = e.response?.data?.detail || e.message
  }
}

async function savePassword() {
  message.value = ''
  okMessage.value = ''
  try {
    const res = await api.post('/api/profile/password', form)
    okMessage.value = res.data.message || '密码修改成功'
    form.old_password = ''
    form.new_password = ''
    form.confirm = ''
  } catch (e) {
    message.value = e.response?.data?.detail || e.message
  }
}

onMounted(load)
</script>

<template>
  <div class="grid-2">
    <section class="card">
      <h2>个人信息</h2>
      <template v-if="profile">
        <p>用户名：<b>{{ profile.user.username }}</b></p>
        <p>角色：<b>{{ profile.user.role === 'admin' ? '管理员' : '普通用户' }}</b></p>
        <p>注册时间：{{ profile.user.created_at }}</p>
        <p>累计识别：<b>{{ profile.total }}</b> 条</p>
        <div class="stats-row">
          <div v-for="s in profile.stats" :key="s.predicted" class="stat-chip">{{ s.predicted }} <b>{{ s.c }}</b></div>
        </div>
      </template>
    </section>

    <section class="card">
      <h2>修改密码</h2>
      <form class="form-stack" @submit.prevent="savePassword">
        <label>原密码<input v-model="form.old_password" type="password" /></label>
        <label>新密码<input v-model="form.new_password" type="password" /></label>
        <label>确认新密码<input v-model="form.confirm" type="password" /></label>
        <p v-if="message" class="error">{{ message }}</p>
        <p v-if="okMessage" class="ok">{{ okMessage }}</p>
        <button class="btn primary">保存</button>
      </form>
    </section>
  </div>
</template>
