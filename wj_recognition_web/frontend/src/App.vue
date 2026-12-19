<script setup>
import { computed } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { api, store } from './store'

const route = useRoute()
const router = useRouter()
const isPublic = computed(() => route.meta.public)

async function logout() {
  try {
    await api.post('/api/auth/logout')
  } catch (e) {
    // 忽略退出时的网络错误
  }
  store.clearUser()
  router.push('/login')
}
</script>

<template>
  <div v-if="isPublic">
    <router-view />
  </div>
  <div v-else class="layout">
    <header class="nav">
      <div class="brand">📎 文具图像识别</div>
      <nav>
        <router-link to="/">识别</router-link>
        <router-link to="/chat">聊天助手</router-link>
        <router-link to="/history">历史</router-link>
        <router-link to="/feedback">反馈</router-link>
        <router-link to="/profile">个人中心</router-link>
        <router-link v-if="store.user && store.user.role === 'admin'" to="/admin">管理后台</router-link>
      </nav>
      <div class="user" v-if="store.user">
        <span>{{ store.user.username }}</span>
        <button class="btn small" @click="logout">退出</button>
      </div>
    </header>
    <main class="container">
      <router-view />
    </main>
  </div>
</template>
