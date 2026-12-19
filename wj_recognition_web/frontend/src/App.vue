<script setup>
import { computed, onMounted, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { api, store } from './store'

const route = useRoute()
const router = useRouter()
const isPublic = computed(() => route.meta.public)

// 导航栏上的购物车数量：登录后加载一次，切换账号时重新加载
onMounted(() => { if (store.user) store.loadCartCount() })
watch(() => store.user && store.user.id, (id) => { if (id) store.loadCartCount() })

async function logout() {
  try {
    await api.post('/api/auth/logout')
  } catch (e) {
    // 忽略退出时的网络错误
  }
  store.clearUser()
  store.cartCount = 0
  router.push('/login')
}
</script>

<template>
  <div v-if="isPublic">
    <router-view />
  </div>
  <div v-else class="layout">
    <header class="nav">
      <span class="brand">
        <svg viewBox="0 0 28 24" aria-hidden="true"><path fill="#2F7A4E" d="M3 20C3 11 9 3.5 25 2c-1 10-6.5 18-16.5 19.6C6.3 22 3 21.9 3 20z"/><path fill="none" stroke="#F5F8EF" stroke-width="1.6" stroke-linecap="round" d="M6.5 18.5C11 14 15.5 9.5 21 5.5"/></svg>
        <b>文具图像识别</b>
      </span>
      <nav>
        <router-link to="/">识别</router-link>
        <router-link to="/chat">聊天助手</router-link>
        <router-link to="/history">历史</router-link>
        <router-link to="/feedback">反馈</router-link>
        <router-link to="/shop">商城<span v-if="store.cartCount" class="nav-badge">{{ store.cartCount }}</span></router-link>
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
