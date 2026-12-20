<script setup>
import { onMounted, ref } from 'vue'
import { api } from '../store'

const tabs = [
  { key: 'dashboard', label: '数据看板' },
  { key: 'users', label: '用户管理' },
  { key: 'records', label: '识别记录' },
  { key: 'models', label: '模型管理' },
  { key: 'feedback', label: '反馈管理' },
  { key: 'corrections', label: '纠错记忆' },
  { key: 'products', label: '商品管理' },
  { key: 'logs', label: '操作日志' }
]

const tab = ref('dashboard')
const message = ref('')
const error = ref('')

const dashboard = ref(null)
const users = ref([])
const userKeyword = ref('')
const records = ref({ items: [], total: 0, page: 1, pages: 1, classes: [] })
const predicted = ref('')
const models = ref(null)
const feedbackList = ref([])
const corrections = ref([])
const logs = ref([])
const uploadRole = ref('cnn')
const uploadFile = ref(null)
const defaultMode = ref('')
const products = ref([])

async function loadProducts() {
  products.value = (await api.get('/api/admin/products')).data
}

async function saveProduct(p) {
  try {
    const res = await api.put(`/api/admin/products/${p.id}`, {
      name: p.name, price: Number(p.price), stock: Number(p.stock), is_on: p.is_on
    })
    setMsg(res.data)
    await loadProducts()
  } catch (e) {
    setErr(e)
  }
}

async function toggleProduct(p) {
  try {
    const res = await api.put(`/api/admin/products/${p.id}`, { is_on: p.is_on ? 0 : 1 })
    setMsg(res.data)
    await loadProducts()
  } catch (e) {
    setErr(e)
  }
}

function setMsg(data) {
  error.value = ''
  message.value = data.message || '操作成功'
}

function setErr(e) {
  message.value = ''
  error.value = e.response?.data?.detail || e.message
}

async function load() {
  error.value = ''
  try {
    if (tab.value === 'dashboard') {
      dashboard.value = (await api.get('/api/admin/dashboard')).data
    } else if (tab.value === 'users') {
      users.value = (await api.get('/api/admin/users', { params: { q: userKeyword.value } })).data
    } else if (tab.value === 'records') {
      records.value = (await api.get('/api/admin/records', {
        params: { page: records.value.page, per_page: 12, predicted: predicted.value }
      })).data
    } else if (tab.value === 'models') {
      models.value = (await api.get('/api/admin/models')).data
      defaultMode.value = models.value.default_mode
    } else if (tab.value === 'feedback') {
      feedbackList.value = (await api.get('/api/admin/feedback')).data
    } else if (tab.value === 'corrections') {
      corrections.value = (await api.get('/api/admin/corrections')).data
    } else if (tab.value === 'products') {
      await loadProducts()
    } else if (tab.value === 'logs') {
      logs.value = (await api.get('/api/admin/logs')).data
    }
  } catch (e) {
    setErr(e)
  }
}

function switchTab(name) {
  tab.value = name
  message.value = ''
  error.value = ''
  load()
}

async function userAction(id, action) {
  if (action === 'delete' && !window.confirm('删除该用户及其记录？')) return
  try {
    const res = await api.post(`/api/admin/users/${id}/${action}`)
    setMsg(res.data)
    await load()
  } catch (e) {
    setErr(e)
  }
}

function searchUsers() {
  load()
}

function changePredicted() {
  records.value.page = 1
  load()
}

function goRecords(p) {
  if (p < 1 || p > records.value.pages) return
  records.value.page = p
  load()
}

function onModelFile(event) {
  uploadFile.value = event.target.files?.[0] || null
}

async function uploadModel() {
  if (!uploadFile.value) {
    error.value = '请选择 .pth 文件'
    return
  }
  const fd = new FormData()
  fd.append('role', uploadRole.value)
  fd.append('model_file', uploadFile.value)
  try {
    const res = await api.post('/api/admin/models/upload', fd)
    setMsg(res.data)
    uploadFile.value = null
    await load()
  } catch (e) {
    setErr(e)
  }
}

async function saveDefault() {
  try {
    const res = await api.post('/api/admin/models/default', { mode: defaultMode.value })
    setMsg(res.data)
    await load()
  } catch (e) {
    setErr(e)
  }
}

async function doneFeedback(id) {
  try {
    const res = await api.post(`/api/admin/feedback/${id}/done`)
    setMsg(res.data)
    await load()
  } catch (e) {
    setErr(e)
  }
}

async function updateCorrection(c, payload, confirmText) {
  if (confirmText && !window.confirm(confirmText)) return
  try {
    const res = await api.put(`/api/admin/corrections/${c.id}`, payload)
    setMsg(res.data)
    await load()
  } catch (e) {
    setErr(e)
  }
}


async function deleteRecord(id) {
  if (!window.confirm('确定删除这条识别记录吗？')) return
  try {
    const res = await api.delete(`/api/admin/records/${id}`)
    setMsg(res.data)
    await load()
  } catch (e) {
    setErr(e)
  }
}

async function deleteModel(key) {
  if (!window.confirm(`确定删除模型文件「${models.value.modes[key]}」吗？`)) return
  try {
    const res = await api.delete(`/api/admin/models/${key}`)
    setMsg(res.data)
    await load()
  } catch (e) {
    setErr(e)
  }
}

async function deleteFeedback(id) {
  if (!window.confirm('确定删除这条反馈吗？')) return
  try {
    const res = await api.delete(`/api/admin/feedback/${id}`)
    setMsg(res.data)
    await load()
  } catch (e) {
    setErr(e)
  }
}

onMounted(load)
</script>

<template>
  <section>
    <div class="tabs">
      <button
        v-for="t in tabs"
        :key="t.key"
        class="tab"
        :class="{ active: tab === t.key }"
        @click="switchTab(t.key)"
      >{{ t.label }}</button>
    </div>

    <p v-if="message" class="ok">{{ message }}</p>
    <p v-if="error" class="error">{{ error }}</p>

    <!-- 数据看板 -->
    <div v-if="tab === 'dashboard' && dashboard" class="card">
      <div class="stat-grid">
        <div class="stat-box"><span>用户数</span><b>{{ dashboard.users_count }}</b></div>
        <div class="stat-box"><span>识别记录</span><b>{{ dashboard.records_count }}</b></div>
        <div class="stat-box"><span>今日识别</span><b>{{ dashboard.today_count }}</b></div>
        <div class="stat-box"><span>待处理反馈</span><b>{{ dashboard.feedback_count }}</b></div>
        <div class="stat-box"><span>待确认纠错</span><b>{{ dashboard.pending_corrections }}</b></div>
        <div class="stat-box"><span>商城订单</span><b>{{ dashboard.orders_count }}</b></div>
        <div class="stat-box"><span>商城销售额</span><b>¥{{ dashboard.shop_income }}</b></div>
      </div>
      <h3>类别分布</h3>
      <div class="stats-row">
        <div v-for="s in dashboard.distribution" :key="s.predicted" class="stat-chip">{{ s.predicted }} <b>{{ s.c }}</b></div>
      </div>
      <h3>最近识别</h3>
      <table>
        <thead><tr><th>图片</th><th>用户</th><th>类别</th><th>置信度</th><th>时间</th></tr></thead>
        <tbody>
          <tr v-for="item in dashboard.recent" :key="item.id">
            <td><img class="thumb" :src="'/uploads/' + item.image" alt="" /></td>
            <td>{{ item.username }}</td>
            <td>{{ item.predicted }}</td>
            <td>{{ item.confidence }}%</td>
            <td>{{ item.created_at }}</td>
          </tr>
        </tbody>
      </table>
    </div>

    <!-- 用户管理 -->
    <div v-if="tab === 'users'" class="card">
      <div class="toolbar">
        <input v-model="userKeyword" placeholder="按用户名搜索" @keyup.enter="searchUsers" />
        <button class="btn" @click="searchUsers">搜索</button>
      </div>
      <table>
        <thead><tr><th>ID</th><th>用户名</th><th>角色</th><th>状态</th><th>注册时间</th><th>操作</th></tr></thead>
        <tbody>
          <tr v-for="u in users" :key="u.id">
            <td>{{ u.id }}</td>
            <td>{{ u.username }}</td>
            <td>{{ u.role }}</td>
            <td>{{ u.is_active ? '正常' : '已禁用' }}</td>
            <td>{{ u.created_at }}</td>
            <td class="btn-row">
              <button class="btn small" @click="userAction(u.id, 'toggle')">{{ u.is_active ? '禁用' : '启用' }}</button>
              <button class="btn small" @click="userAction(u.id, 'reset')">重置密码</button>
              <button class="btn small danger" @click="userAction(u.id, 'delete')">删除</button>
            </td>
          </tr>
        </tbody>
      </table>
    </div>

    <!-- 识别记录 -->
    <div v-if="tab === 'records'" class="card">
      <div class="toolbar">
        <select v-model="predicted" @change="changePredicted">
          <option value="">全部类别</option>
          <option v-for="c in records.classes" :key="c" :value="c">{{ c }}</option>
        </select>
        <a class="btn small" href="/api/admin/records/export">导出 CSV</a>
      </div>
      <table>
        <thead><tr><th>ID</th><th>图片</th><th>用户</th><th>类别</th><th>置信度</th><th>模式</th><th>时间</th><th>操作</th></tr></thead>
        <tbody>
          <tr v-for="item in records.items" :key="item.id">
            <td>{{ item.id }}</td>
            <td><img class="thumb" :src="'/uploads/' + item.image" alt="" /></td>
            <td>{{ item.username }}</td>
            <td>{{ item.predicted }}</td>
            <td>{{ item.confidence }}%</td>
            <td>{{ item.mode_label }}</td>
            <td>{{ item.created_at }}</td>
            <td><button class="btn small danger" @click="deleteRecord(item.id)">删除</button></td>
          </tr>
          <tr v-if="records.items.length === 0"><td colspan="8" class="muted center">暂无记录</td></tr>
        </tbody>
      </table>
      <div class="pager">
        <button class="btn small" :disabled="records.page <= 1" @click="goRecords(records.page - 1)">上一页</button>
        <span>{{ records.page }} / {{ records.pages }}（共 {{ records.total }} 条）</span>
        <button class="btn small" :disabled="records.page >= records.pages" @click="goRecords(records.page + 1)">下一页</button>
      </div>
    </div>

    <!-- 模型管理 -->
    <div v-if="tab === 'models' && models" class="card">
      <h3>默认预测模式</h3>
      <div class="toolbar">
        <select v-model="defaultMode">
          <option v-for="(label, key) in models.modes" :key="key" :value="key">{{ label }}</option>
        </select>
        <button class="btn primary small" @click="saveDefault">设为默认</button>
      </div>
      <h3>上传模型</h3>
      <div class="toolbar">
        <select v-model="uploadRole">
          <template v-for="(label, key) in models.modes" :key="key">
            <option v-if="key !== 'ensemble'" :value="key">{{ label }}</option>
          </template>
        </select>
        <input type="file" accept=".pth" @change="onModelFile" />
        <button class="btn small" @click="uploadModel">上传</button>
      </div>
      <table>
        <thead><tr><th>模型</th><th>状态</th><th>架构</th><th>准确率</th><th>轮数</th><th>大小(MB)</th><th>更新时间</th><th>操作</th></tr></thead>
        <tbody>
          <tr v-for="(info, key) in models.model_info" :key="key">
            <td>{{ models.modes[key] }}</td>
            <td>{{ info ? '已加载' : '未上传' }}</td>
            <td>{{ info ? info.arch : '-' }}</td>
            <td>{{ info ? info.accuracy : '-' }}</td>
            <td>{{ info ? info.epochs : '-' }}</td>
            <td>{{ info ? info.file_size : '-' }}</td>
            <td>{{ info ? info.updated_at : '-' }}</td>
            <td><button v-if="info" class="btn small danger" @click="deleteModel(key)">删除</button><span v-else>-</span></td>
          </tr>
        </tbody>
      </table>
    </div>

    <!-- 反馈管理 -->
    <div v-if="tab === 'feedback'" class="card">
      <table>
        <thead><tr><th>ID</th><th>用户</th><th>内容</th><th>状态</th><th>时间</th><th>操作</th></tr></thead>
        <tbody>
          <tr v-for="item in feedbackList" :key="item.id">
            <td>{{ item.id }}</td>
            <td>{{ item.username }}</td>
            <td>{{ item.content }}</td>
            <td>{{ item.status }}</td>
            <td>{{ item.created_at }}</td>
            <td class="btn-row">
              <button class="btn small" :disabled="item.status === '已处理'" @click="doneFeedback(item.id)">标记已处理</button>
              <button class="btn small danger" @click="deleteFeedback(item.id)">删除</button>
            </td>
          </tr>
        </tbody>
      </table>
    </div>

    <!-- 纠错记忆 -->
    <div v-if="tab === 'corrections'" class="card">
      <h2>纠错记忆 <span class="muted small">用户提交后需确认生效，生效后同一张图会自动识别为纠正类别</span></h2>
      <table>
        <thead><tr><th>ID</th><th>用户</th><th>原识别</th><th>纠正为</th><th>备注</th><th>命中</th><th>状态</th><th>时间</th><th>操作</th></tr></thead>
        <tbody>
          <tr v-for="c in corrections" :key="c.id">
            <td>{{ c.id }}</td>
            <td>{{ c.username }}</td>
            <td>{{ c.predicted }}</td>
            <td><b>{{ c.correct_class }}</b></td>
            <td>{{ c.note || '-' }}</td>
            <td>{{ c.hits }}</td>
            <td>
              <span :class="c.status === '生效' ? 'tag-ok' : (c.status === '待确认' ? 'tag-warn' : '')">{{ c.status }}</span>
            </td>
            <td>{{ c.created_at }}</td>
            <td class="btn-row">
              <button v-if="c.status === '待确认'" class="btn small primary" @click="updateCorrection(c, { status: '生效' }, '确认后这张图会自动按纠正类别识别，确定？')">确认生效</button>
              <button v-if="c.status === '生效'" class="btn small" @click="updateCorrection(c, { status: '已撤销' }, '撤销后这张图将恢复模型原识别结果，确定？')">撤销</button>
              <button v-if="c.status === '已撤销'" class="btn small" @click="updateCorrection(c, { status: '生效' })">恢复生效</button>
              <button class="btn small danger" @click="updateCorrection(c, { deleted: true }, '确定删除这条纠错记忆？')">删除</button>
            </td>
          </tr>
          <tr v-if="!corrections.length"><td colspan="9" class="muted">暂无纠错记忆</td></tr>
        </tbody>
      </table>
    </div>

    <!-- 商品管理 -->
    <div v-if="tab === 'products'" class="card">
      <h2>商品管理 <span class="muted small">共 {{ products.length }} 件，下架后商城不再展示</span></h2>
      <table>
        <thead><tr><th>图片</th><th>名称</th><th>类别</th><th>价格(¥)</th><th>库存</th><th>已售</th><th>状态</th><th>操作</th></tr></thead>
        <tbody>
          <tr v-for="p in products" :key="p.id">
            <td><img class="thumb" :src="p.image" alt="" /></td>
            <td><input v-model="p.name" class="cell-input wide" /></td>
            <td>{{ p.category }}</td>
            <td><input v-model="p.price" type="number" min="0" step="0.1" class="cell-input" /></td>
            <td><input v-model="p.stock" type="number" min="0" step="1" class="cell-input" /></td>
            <td>{{ p.sales }}</td>
            <td>{{ p.is_on ? '在售' : '已下架' }}</td>
            <td class="btn-row">
              <button class="btn small primary" @click="saveProduct(p)">保存</button>
              <button class="btn small" @click="toggleProduct(p)">{{ p.is_on ? '下架' : '上架' }}</button>
            </td>
          </tr>
        </tbody>
      </table>
    </div>

    <!-- 操作日志 -->
    <div v-if="tab === 'logs'" class="card">
      <table>
        <thead><tr><th>ID</th><th>用户</th><th>操作</th><th>详情</th><th>时间</th></tr></thead>
        <tbody>
          <tr v-for="item in logs" :key="item.id">
            <td>{{ item.id }}</td>
            <td>{{ item.username || '-' }}</td>
            <td>{{ item.action }}</td>
            <td>{{ item.detail }}</td>
            <td>{{ item.created_at }}</td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>
</template>
