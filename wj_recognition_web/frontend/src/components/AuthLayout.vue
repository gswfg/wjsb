<script setup>
import { ref } from 'vue'
import ShowcaseCarousel from './ShowcaseCarousel.vue'

// 登录 / 注册页共用的外层：顶部栏 + 介绍区 + 表单卡片 + 弧形轮播，登录前就能浏览
defineProps({
  title: { type: String, default: '' },
  subtitle: { type: String, default: '' },
  actionText: { type: String, default: '登录后开始识别' },
})

const card = ref(null)

function goForm() {
  document.querySelector('.sc-overlay .sc-close')?.click()
  card.value?.scrollIntoView({ behavior: 'smooth', block: 'center' })
  card.value?.querySelector('input')?.focus({ preventScroll: true })
}
</script>

<template>
  <div class="landing">
    <header class="landing-bar">
      <span class="brand">
        <svg viewBox="0 0 28 24" aria-hidden="true"><path fill="#2F7A4E" d="M3 20C3 11 9 3.5 25 2c-1 10-6.5 18-16.5 19.6C6.3 22 3 21.9 3 20z"/><path fill="none" stroke="#F5F8EF" stroke-width="1.6" stroke-linecap="round" d="M6.5 18.5C11 14 15.5 9.5 21 5.5"/></svg>
        <b>文具图像识别</b>
      </span>
      <nav>
        <router-link to="/login">登录</router-link>
        <router-link to="/register">注册</router-link>
        <router-link to="/shop">文具商城</router-link>
      </nav>
    </header>

    <section class="landing-hero container">
      <div class="landing-copy">
        <span class="hero-badge">6 类文具 · 10 种识别模型</span>
        <h1><span>一眼认出</span><span>桌上的每件文具</span></h1>
        <p>上传、多选或拍照，模型即刻判断它属于哪类文具，并给出置信度与各类别概率。</p>
        <ul class="landing-points">
          <li>一次最多识别 30 张图片，也可以直接打开摄像头拍照</li>
          <li>点击下方卡片，查看每类文具的介绍和识别提示</li>
          <li>识别结果可以顺手到文具商城里挑同类文具</li>
        </ul>
      </div>
      <div ref="card" class="auth-card">
        <h1>{{ title }}</h1>
        <p class="muted">{{ subtitle }}</p>
        <slot />
      </div>
    </section>

    <ShowcaseCarousel>
      <template #actions="{ item }">
        <button type="button" class="btn primary" @click="goForm">{{ actionText }}{{ item.name }}</button>
      </template>
    </ShowcaseCarousel>

    <footer class="landing-foot">演示商城，不产生真实交易</footer>
  </div>
</template>
