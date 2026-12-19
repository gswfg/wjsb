<script setup>
import { computed, onBeforeUnmount, onMounted, reactive, ref, watch } from 'vue'
import { useRoute } from 'vue-router'
import { api, store } from '../store'
import { CLASSES } from '../data/classes'

const route = useRoute()
const tab = ref('shop')
const products = ref([])
const categories = ref([])
const category = ref('')
const keyword = ref('')
const cart = reactive({ items: [], count: 0, total: 0 })
const cartOpen = ref(false)
const orders = ref([])
const detail = ref(null)
const detailQty = ref(1)
const checkout = reactive({ address: '' })
const checkingOut = ref(false)
const busy = ref(false)
const toast = ref('')
let toastTimer = 0

const money = (n) => '¥' + Number(n || 0).toFixed(2)
const classOptions = computed(() => {
  const names = new Set(categories.value)
  const known = CLASSES.filter((c) => names.has(c.name)).map((c) => c.name)
  return [...known, ...categories.value.filter((c) => !known.includes(c))]
})

function notify(text) {
  toast.value = text
  clearTimeout(toastTimer)
  toastTimer = setTimeout(() => { toast.value = '' }, 2200)
}

function fail(e) {
  notify(e.response?.data?.detail || e.message || '操作失败')
}

function setCart(data) {
  cart.items = data.items
  cart.count = data.count
  cart.total = data.total
  store.cartCount = data.count
}

async function loadProducts() {
  try {
    const res = await api.get('/api/shop/products', {
      params: { category: category.value, q: keyword.value.trim() }
    })
    products.value = res.data.items
    categories.value = res.data.categories
  } catch (e) {
    fail(e)
  }
}

async function loadCart() {
  try {
    setCart((await api.get('/api/shop/cart')).data)
  } catch (e) {
    fail(e)
  }
}

async function loadOrders() {
  try {
    orders.value = (await api.get('/api/shop/orders')).data
  } catch (e) {
    fail(e)
  }
}

function pickCategory(name) {
  category.value = name
  loadProducts()
}

function search() {
  loadProducts()
}

function openDetail(p) {
  detail.value = p
  detailQty.value = 1
}

async function addToCart(p, quantity = 1) {
  if (busy.value) return
  busy.value = true
  try {
    const res = await api.post('/api/shop/cart', { product_id: p.id, quantity })
    setCart(res.data.cart)
    notify(res.data.message)
    detail.value = null
    cartOpen.value = true
  } catch (e) {
    fail(e)
  } finally {
    busy.value = false
  }
}

async function changeQty(item, delta) {
  const next = item.quantity + delta
  if (next < 0) return
  if (next === 0) return removeItem(item)
  if (next > item.stock) {
    notify(`库存不足，最多可购买 ${item.stock} 件`)
    return
  }
  try {
    setCart((await api.put(`/api/shop/cart/${item.id}`, { quantity: next })).data.cart)
  } catch (e) {
    fail(e)
  }
}

async function removeItem(item) {
  try {
    setCart((await api.delete(`/api/shop/cart/${item.id}`)).data.cart)
  } catch (e) {
    fail(e)
  }
}

async function clearCart() {
  if (!window.confirm('清空购物车？')) return
  try {
    setCart((await api.delete('/api/shop/cart')).data.cart)
  } catch (e) {
    fail(e)
  }
}

function startCheckout() {
  checkout.address = ''
  checkingOut.value = true
}

async function submitOrder() {
  if (checkingOut.value !== true) return
  checkingOut.value = 'submitting'
  try {
    const res = await api.post('/api/shop/orders', { address: checkout.address })
    // 下单成功后购物车会被清空
    setCart({ items: [], count: 0, total: 0 })
    notify(res.data.message)
    checkingOut.value = false
    cartOpen.value = false
    tab.value = 'orders'
    await Promise.all([loadOrders(), loadProducts()])
  } catch (e) {
    fail(e)
  }
}

async function pay(order) {
  try {
    const res = await api.post(`/api/shop/orders/${order.id}/pay`)
    notify(res.data.message)
    await loadOrders()
  } catch (e) {
    fail(e)
  }
}

async function cancel(order) {
  if (!window.confirm('取消这个订单？')) return
  try {
    const res = await api.post(`/api/shop/orders/${order.id}/cancel`)
    notify(res.data.message)
    await Promise.all([loadOrders(), loadProducts()])
  } catch (e) {
    fail(e)
  }
}

const STATUS = {
  '待付款': 'pending',
  '已支付': 'paid',
  '已取消': 'cancelled',
}

function onKey(e) {
  if (e.key === 'Escape') {
    detail.value = null
    cartOpen.value = false
  }
}

watch(() => route.query.category, (v) => {
  category.value = typeof v === 'string' ? v : ''
  loadProducts()
})

onMounted(() => {
  category.value = typeof route.query.category === 'string' ? route.query.category : ''
  loadProducts()
  loadCart()
  document.addEventListener('keydown', onKey)
})
onBeforeUnmount(() => {
  clearTimeout(toastTimer)
  document.removeEventListener('keydown', onKey)
})
</script>

<template>
  <section>
    <div class="shop-head">
      <div>
        <h2>文具商城</h2>
        <p class="muted small" style="margin: 4px 0 0">识别出文具后，可以在这里挑同类文具。演示商城，不产生真实交易。</p>
      </div>
      <div class="shop-head-right">
        <div class="tabs" style="margin: 0">
          <button class="tab" :class="{ active: tab === 'shop' }" @click="tab = 'shop'">商品</button>
          <button class="tab" :class="{ active: tab === 'orders' }" @click="tab = 'orders'; loadOrders()">我的订单</button>
        </div>
        <button class="btn cart-btn" @click="cartOpen = true">
          购物车<span class="cart-badge">{{ cart.count }}</span>
        </button>
      </div>
    </div>

    <template v-if="tab === 'shop'">
      <div class="toolbar">
        <button class="chip" :class="{ active: !category }" @click="pickCategory('')">全部</button>
        <button
          v-for="c in classOptions"
          :key="c"
          class="chip"
          :class="{ active: category === c }"
          @click="pickCategory(c)"
        >{{ c }}</button>
        <input v-model="keyword" class="shop-search" placeholder="搜索文具，如：笔记本" @keyup.enter="search" />
        <button class="btn" @click="search">搜索</button>
      </div>
      <p class="muted small" style="margin: 0 0 12px">共 {{ products.length }} 件商品</p>
      <div class="product-grid">
        <div v-for="p in products" :key="p.id" class="product-card">
          <button type="button" class="product-img" @click="openDetail(p)">
            <img :src="p.image" :alt="p.name" />
            <span class="product-cat">{{ p.category }}</span>
          </button>
          <div class="product-body">
            <button type="button" class="product-name" @click="openDetail(p)">{{ p.name }}</button>
            <p class="product-desc">{{ p.description }}</p>
            <div class="product-foot">
              <span class="price">{{ money(p.price) }}</span>
              <span class="muted small">{{ p.stock > 0 ? `库存 ${p.stock}` : '暂时缺货' }}</span>
              <button class="btn small primary" :disabled="p.stock <= 0 || busy" @click="addToCart(p)">加入购物车</button>
            </div>
          </div>
        </div>
        <p v-if="products.length === 0" class="muted" style="grid-column: 1 / -1; text-align: center; padding: 30px 0">
          没有找到相关商品，换个关键词试试
        </p>
      </div>
    </template>

    <div v-else class="card">
      <h2>我的订单</h2>
      <p v-if="orders.length === 0" class="muted">还没有订单，先去挑几件文具吧</p>
      <div v-for="o in orders" :key="o.id" class="order-item">
        <div class="order-head">
          <span><b>订单 #{{ o.id }}</b> <span class="muted small">{{ o.created_at }}</span></span>
          <span class="order-right">
            <span class="stat-chip" :class="STATUS[o.status]">{{ o.status }}</span>
            <b>{{ money(o.total) }}</b>
            <template v-if="o.status === '待付款'">
              <button class="btn small primary" @click="pay(o)">模拟支付</button>
              <button class="btn small" @click="cancel(o)">取消订单</button>
            </template>
          </span>
        </div>
        <div class="order-lines">
          <div v-for="(it, i) in o.items" :key="i" class="order-line">
            <img :src="it.image" alt="" />
            <span class="order-line-name">{{ it.name }}</span>
            <span class="muted small">{{ money(it.price) }} × {{ it.quantity }}</span>
          </div>
        </div>
        <p v-if="o.address" class="muted small" style="margin: 8px 0 0">备注：{{ o.address }}</p>
      </div>
    </div>

    <!-- 购物车抽屉 -->
    <Teleport to="body">
      <div v-if="cartOpen" class="drawer-overlay" @click.self="cartOpen = false">
        <aside class="drawer">
          <div class="drawer-head">
            <h2>购物车 <span class="muted small">{{ cart.count }} 件</span></h2>
            <button v-if="cart.items.length" class="btn small danger" @click="clearCart">清空</button>
            <button class="drawer-close" aria-label="关闭购物车" @click="cartOpen = false">×</button>
          </div>
          <p v-if="cart.items.length === 0" class="muted center" style="padding: 40px 0">购物车是空的，先挑几件文具吧</p>
          <div v-for="it in cart.items" :key="it.id" class="cart-item">
            <img :src="it.image" alt="" />
            <div class="cart-item-body">
              <p class="cart-item-name">{{ it.name }}</p>
              <p class="muted small" style="margin: 0">{{ money(it.price) }} · {{ it.category }}<span v-if="!it.is_on"> · 已下架</span></p>
              <div class="qty">
                <button type="button" aria-label="减少" @click="changeQty(it, -1)">−</button>
                <span>{{ it.quantity }}</span>
                <button type="button" aria-label="增加" @click="changeQty(it, 1)">＋</button>
                <button type="button" class="qty-remove" @click="removeItem(it)">移除</button>
              </div>
            </div>
            <b class="cart-item-sub">{{ money(it.subtotal) }}</b>
          </div>
          <div v-if="cart.items.length" class="drawer-foot">
            <p class="cart-total">合计 <b>{{ money(cart.total) }}</b></p>
            <template v-if="checkingOut === true">
              <textarea v-model="checkout.address" rows="2" placeholder="备注（选填），例如：周五下午送到教室"></textarea>
              <p class="muted small" style="margin: 6px 0 0">演示商城不会真实扣款，点「提交订单」即可。</p>
              <div class="btn-row" style="margin-top: 10px">
                <button class="btn primary block" style="margin-top: 0" :disabled="checkingOut !== true" @click="submitOrder">提交订单</button>
                <button class="btn" @click="checkingOut = false">返回</button>
              </div>
            </template>
            <button v-else class="btn primary block" :disabled="cart.items.some((i) => !i.is_on)" @click="startCheckout">去结算</button>
          </div>
        </aside>
      </div>
    </Teleport>

    <!-- 商品详情 -->
    <Teleport to="body">
      <div v-if="detail" class="sc-overlay" @click.self="detail = null">
        <div class="sc-modal product-modal" role="dialog" aria-modal="true">
          <button type="button" class="sc-close" aria-label="关闭" @click="detail = null">×</button>
          <img class="product-modal-img" :src="detail.image" :alt="detail.name" />
          <div class="sc-modal-body">
            <span class="sc-tag">{{ detail.category }}</span>
            <h2>{{ detail.name }}</h2>
            <p class="price big">{{ money(detail.price) }}</p>
            <p class="sc-intro">{{ detail.description }}</p>
            <p class="muted small">库存 {{ detail.stock }} 件 · 已售 {{ detail.sales }} 件</p>
            <div class="btn-row" style="margin-top: 18px">
              <span class="qty">
                <button type="button" aria-label="减少" @click="detailQty = Math.max(1, detailQty - 1)">−</button>
                <span>{{ detailQty }}</span>
                <button type="button" aria-label="增加" @click="detailQty = Math.min(detail.stock, detailQty + 1)">＋</button>
              </span>
              <button class="btn primary" :disabled="detail.stock <= 0 || busy" @click="addToCart(detail, detailQty)">加入购物车</button>
            </div>
          </div>
        </div>
      </div>
    </Teleport>

    <Transition name="toast"><div v-if="toast" class="toast">{{ toast }}</div></Transition>
  </section>
</template>
