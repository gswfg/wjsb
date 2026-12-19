import { createRouter, createWebHistory } from 'vue-router'
import { store } from './store'

import Login from './views/Login.vue'
import Register from './views/Register.vue'
import Home from './views/Home.vue'
import ChatAssistant from './views/ChatAssistant.vue'
import History from './views/History.vue'
import Profile from './views/Profile.vue'
import Feedback from './views/Feedback.vue'
import Shop from './views/Shop.vue'
import Admin from './views/Admin.vue'

const routes = [
  { path: '/login', component: Login, meta: { public: true } },
  { path: '/register', component: Register, meta: { public: true } },
  { path: '/', component: Home },
  { path: '/chat', component: ChatAssistant },
  { path: '/history', component: History },
  { path: '/profile', component: Profile },
  { path: '/feedback', component: Feedback },
  { path: '/shop', component: Shop },
  { path: '/admin', component: Admin, meta: { admin: true } },
  { path: '/:pathMatch(.*)*', redirect: '/' }
]

const router = createRouter({
  history: createWebHistory(),
  routes
})

router.beforeEach(async (to) => {
  if (!store.loaded) await store.loadUser()
  if (to.meta.public) {
    if (store.user) return '/'
    return true
  }
  if (!store.user) return { path: '/login', query: { next: to.fullPath } }
  if (to.meta.admin && store.user.role !== 'admin') return '/'
  return true
})

export default router
