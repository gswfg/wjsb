<script setup>
import { reactive, ref } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { api, store } from '../store'
import AuthLayout from '../components/AuthLayout.vue'

const router = useRouter()
const route = useRoute()
const form = reactive({ username: '', password: '', remember: false })
const message = ref('')
const loading = ref(false)

async function submit() {
  message.value = ''
  if (!form.username.trim() || !form.password) {
    message.value = '请输入用户名和密码'
    return
  }
  loading.value = true
  try {
    const res = await api.post('/api/auth/login', {
      username: form.username,
      password: form.password,
      remember: form.remember
    })
    store.setUser(res.data.user)
    store.loadCartCount()
    const next = route.query.next || (res.data.user.role === 'admin' ? '/admin' : '/')
    router.push(next)
  } catch (e) {
    message.value = e.response?.data?.detail || e.message
  } finally {
    loading.value = false
  }
}
</script>

<template>
  <AuthLayout title="登录账号" subtitle="登录后上传或拍摄文具图片，自动识别类别" action-text="登录后识别">
    <form class="form-stack" @submit.prevent="submit">
      <label>用户名<input v-model="form.username" autocomplete="username" /></label>
      <label>密码<input v-model="form.password" type="password" autocomplete="current-password" /></label>
      <label class="remember-line">
        <input v-model="form.remember" type="checkbox" /> 记住我（7 天内免登录）
      </label>
      <p v-if="message" class="error">{{ message }}</p>
      <button class="btn primary block" :disabled="loading">{{ loading ? '登录中...' : '登录' }}</button>
    </form>
    <div class="auth-foot">
      <span>没有账号？<router-link to="/register">注册</router-link></span>
      <span class="muted small">演示：admin / admin123</span>
    </div>
  </AuthLayout>
</template>
