import { reactive } from 'vue'
import axios from 'axios'

export const api = axios.create({ baseURL: '', withCredentials: true })

export const store = reactive({
  user: null,
  loaded: false,
  async loadUser(force = false) {
    if (this.loaded && !force) return this.user
    try {
      const res = await api.get('/api/auth/me')
      this.user = res.data
    } catch (e) {
      this.user = null
    }
    this.loaded = true
    return this.user
  },
  setUser(user) {
    this.user = user
    this.loaded = true
  },
  clearUser() {
    this.user = null
    this.loaded = true
  }
})
