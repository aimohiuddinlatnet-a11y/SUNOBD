import { createApp } from 'vue'
import { createPinia } from 'pinia'
import './style.css'
import App from './App.vue'
import router from './router'
import { i18n, ready } from './i18n'
import { vRoving } from './directives/roving'
import { vToolbar } from './directives/toolbar'
import { useThemeStore } from './theme/themeStore'

// The starting language loads first; if that fails the app still starts, in English.
const pinia = createPinia()
// The theme is painted before the first render (index.html also sets it before the stylesheet applies, so no flash).
useThemeStore(pinia).init()

ready.catch(() => undefined).finally(() => createApp(App).use(pinia).use(router).use(i18n).directive('roving', vRoving).directive('toolbar', vToolbar).mount('#app'))
