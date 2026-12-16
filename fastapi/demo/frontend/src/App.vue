<script setup>
import { onMounted, reactive, ref } from 'vue'
import axios from 'axios'

const API = 'http://127.0.0.1:8000'

const items = ref([])
const loading = ref(false)
const message = ref('')
const showDialog = ref(false)
const editingId = ref(null)
const form = reactive({ name: '', price: '' })

async function loadItems() {
  loading.value = true
  try {
    const res = await axios.get(`${API}/items`)
    items.value = res.data
  } catch (e) {
    message.value = '加载失败：' + (e.response?.data?.detail || e.message)
  } finally {
    loading.value = false
  }
}

// 打开添加弹窗
function openAddDialog() {
  editingId.value = null
  form.name = ''
  form.price = ''
  showDialog.value = true
}

// 打开编辑弹窗
function openEditDialog(item) {
  editingId.value = item.id
  form.name = item.name
  form.price = item.price
  showDialog.value = true
}

function closeDialog() {
  showDialog.value = false
}

async function saveItem() {
  if (!form.name.trim()) {
    message.value = '请填写商品名称'
    return
  }
  if (form.price === '' || Number(form.price) < 0) {
    message.value = '请填写正确的价格'
    return
  }
  const payload = { name: form.name.trim(), price: Number(form.price) }
  try {
    if (editingId.value === null) {
      await axios.post(`${API}/items`, payload)
      message.value = '新增成功'
    } else {
      await axios.put(`${API}/items/${editingId.value}`, payload)
      message.value = '修改成功'
    }
    showDialog.value = false
    await loadItems()
  } catch (e) {
    message.value = '保存失败：' + (e.response?.data?.detail || e.message)
  }
}

async function deleteItem(item) {
  if (!window.confirm(`确定删除「${item.name}」吗？`)) return
  try {
    await axios.delete(`${API}/items/${item.id}`)
    message.value = '删除成功'
    await loadItems()
  } catch (e) {
    message.value = '删除失败：' + (e.response?.data?.detail || e.message)
  }
}

onMounted(loadItems)
</script>

<template>
  <div class="container">
    <!-- 模块1：页面容器和标题 -->
    <header class="header">
      <h1>文具商品管理系统</h1>
      <p>Vue 3 + Axios 调用 FastAPI + MySQL 接口</p>
    </header>

    <p v-if="message" class="message">{{ message }}</p>

    <!-- 模块2：添加商品按钮 -->
    <div class="toolbar">
      <button class="btn-primary" @click="openAddDialog">+ 添加商品</button>
    </div>

    <!-- 模块3/4/5：商品列表表格（表头、表体）+ 空状态提示 -->
    <div class="table-wrap">
      <p v-if="loading" class="empty">加载中...</p>
      <table v-else>
        <thead>
          <tr>
            <th>ID</th>
            <th>名称</th>
            <th>价格</th>
            <th>操作</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="item in items" :key="item.id">
            <td>{{ item.id }}</td>
            <td>{{ item.name }}</td>
            <td>¥ {{ item.price }}</td>
            <td class="actions">
              <button class="btn-small" @click="openEditDialog(item)">编辑</button>
              <button class="btn-small danger" @click="deleteItem(item)">删除</button>
            </td>
          </tr>
          <tr v-if="items.length === 0">
            <td colspan="4" class="empty">暂无商品，点击“添加商品”开始</td>
          </tr>
        </tbody>
      </table>
    </div>

    <!-- 模块6/7/8：弹窗（外层容器 + 背景遮罩 + 表单） -->
    <div v-if="showDialog" class="modal-mask" @click.self="closeDialog">
      <div class="modal">
        <h2>{{ editingId === null ? '添加商品' : '编辑商品' }}</h2>
        <form @submit.prevent="saveItem">
          <label>
            名称
            <input v-model="form.name" type="text" placeholder="例如：铅笔" />
          </label>
          <label>
            价格
            <input v-model="form.price" type="number" min="0" step="0.5" placeholder="例如：3" />
          </label>
          <div class="modal-actions">
            <button type="button" @click="closeDialog">取消</button>
            <button type="submit" class="btn-primary">保存</button>
          </div>
        </form>
      </div>
    </div>
  </div>
</template>

<style scoped>
.container {
  max-width: 900px;
  margin: 0 auto;
  padding: 28px 16px 48px;
}

.header {
  text-align: center;
  margin-bottom: 18px;
}

.header h1 {
  margin: 0 0 8px;
  font-size: 28px;
  color: #4f46e5;
}

.header p {
  margin: 0;
  color: #64748b;
  font-size: 14px;
}

.message {
  color: #4f46e5;
  font-size: 13px;
  margin: 0 0 10px;
}

.toolbar {
  display: flex;
  justify-content: flex-end;
  margin-bottom: 12px;
}

button {
  padding: 8px 16px;
  border: none;
  border-radius: 8px;
  background: #e2e8f0;
  color: #1e293b;
  cursor: pointer;
  font-size: 13px;
}

button:hover { background: #cbd5e1; }

.btn-primary {
  background: #4f46e5;
  color: #fff;
}

.btn-primary:hover { background: #4338ca; }

.btn-small { padding: 5px 10px; }

.btn-small.danger {
  background: #fee2e2;
  color: #b91c1c;
}

.btn-small.danger:hover { background: #fecaca; }

.table-wrap {
  background: #fff;
  border-radius: 14px;
  padding: 8px 16px;
  box-shadow: 0 6px 24px rgba(15, 23, 42, 0.06);
}

table {
  width: 100%;
  border-collapse: collapse;
  font-size: 14px;
}

th, td {
  padding: 10px 8px;
  text-align: left;
  border-bottom: 1px solid #f1f5f9;
}

th {
  color: #64748b;
  font-size: 13px;
  font-weight: 600;
}

.actions {
  display: flex;
  gap: 8px;
}

.empty {
  text-align: center;
  color: #94a3b8;
  padding: 20px;
}

.modal-mask {
  position: fixed;
  inset: 0;
  background: rgba(15, 23, 42, 0.45);
  display: flex;
  align-items: center;
  justify-content: center;
  z-index: 10;
}

.modal {
  background: #fff;
  border-radius: 14px;
  padding: 22px;
  width: 320px;
  max-width: 90vw;
  box-shadow: 0 20px 60px rgba(15, 23, 42, 0.25);
}

.modal h2 {
  margin: 0 0 16px;
  font-size: 17px;
}

.modal label {
  display: block;
  font-size: 13px;
  color: #475569;
  margin-bottom: 12px;
}

.modal input {
  width: 100%;
  margin-top: 6px;
  padding: 8px 10px;
  border: 1px solid #cbd5e1;
  border-radius: 8px;
  font-size: 14px;
}

.modal input:focus {
  outline: none;
  border-color: #6366f1;
}

.modal-actions {
  display: flex;
  justify-content: flex-end;
  gap: 8px;
  margin-top: 18px;
}
</style>
