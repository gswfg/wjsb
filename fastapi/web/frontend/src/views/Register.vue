<script setup>
import { reactive, ref } from 'vue'
import { useRouter } from 'vue-router'
import { api } from '../store'

const router = useRouter()
const form = reactive({ username: '', password: '', confirm: '' })
const message = ref('')
const okMessage = ref('')
const loading = ref(false)

async function submit() {
  message.value = ''
  okMessage.value = ''
  loading.value = true
  try {
    const res = await api.post('/api/auth/register', form)
    okMessage.value = res.data.message || '注册成功，请登录'
    setTimeout(() => router.push('/login'), 800)
  } catch (e) {
    message.value = e.response?.data?.detail || e.message
  } finally {
    loading.value = false
  }
}
</script>

<template>
  <div class="auth-page">
    <div class="auth-card">
      <h1>注册账号</h1>
      <p class="muted">注册后即可使用文具识别功能</p>
      <form class="form-stack" @submit.prevent="submit">
        <label>用户名<input v-model="form.username" autocomplete="username" /></label>
        <label>密码<input v-model="form.password" type="password" autocomplete="new-password" /></label>
        <label>确认密码<input v-model="form.confirm" type="password" autocomplete="new-password" /></label>
        <p v-if="message" class="error">{{ message }}</p>
        <p v-if="okMessage" class="ok">{{ okMessage }}</p>
        <button class="btn primary block" :disabled="loading">{{ loading ? '提交中...' : '注册' }}</button>
      </form>
      <div class="auth-foot">
        <span>已有账号？<router-link to="/login">返回登录</router-link></span>
      </div>
    </div>
  </div>
</template>
