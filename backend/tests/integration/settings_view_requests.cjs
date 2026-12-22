// 執行 SettingsView.vue 的四個任務動作（依樣板 @click 的實際參數），檢查送出的請求。
// 不需要安裝前端套件。用法：node settings_view_requests.cjs <SettingsView.vue>
const fs = require('fs')
const assert = require('assert')

const source = fs.readFileSync(process.argv[2], 'utf8')
const script = source.match(/<script>([\s\S]*?)<\/script>/)[1]
  .replace(/^\s*import .*$/gm, '')
  .replace('export default', 'return ')
  .replace(/process\.env\.VUE_APP_API_URL/g, '""')

const calls = []
const links = []
const axios = { post: async (url, body) => { calls.push([url, body]); return { data: { status: 'success', data: {}, deleted: [] } } } }
const sessionStorage = { getItem: () => 'u' }
const window = { URL: { createObjectURL: () => 'blob:x', revokeObjectURL() {} } }
const document = {
  body: { appendChild() {} },
  createElement: () => ({ setAttribute(k, v) { this[k] = v; if (k === 'download') links.push(v) }, click() {}, remove() {} }),
}
// 其他 import 進來的名稱（元件等）一律給空物件
const names = [...source.matchAll(/^\s*import\s+(\w+)/gm)].map(m => m[1]).filter(n => n !== 'axios')
const component = new Function('axios', 'sessionStorage', 'window', 'document', ...names, script)(
  axios, sessionStorage, window, document, ...names.map(() => ({})))

const NORMAL = { api: 'xgb', status: 'success', task_id: '20261201_100000', task_path: '20261201_100000', start_time: '20261201_100000' }
const SYNTHETIC = { api: 'synthetic', status: 'success', task_id: '20261201_110000_ab12cd34', task_path: 'synthetic/20261201_110000_ab12cd34', start_time: '20261201_110001' }

function click(method, task) {
  const m = source.match(new RegExp(`@click="(${method}\\([^"]*\\))"`))
  assert(m, `找不到 ${method} 按鈕`)
  const vm = Object.assign(Object.create(component.methods), {
    modal: {}, tasks: [], $t: k => k, openModalNotification() {}, openModalFinishDelete() {},
  })
  return new Function('vm', 'task', `return vm.${m[1]}`)(vm, task)
}

async function main() {
  for (const task of [NORMAL, SYNTHETIC]) {
    calls.length = links.length = 0
    await click('getStatus', task)
    await click('downloadReport', task)
    await click('terminateTask', task)
    assert.deepStrictEqual(calls, [
      ['/get-status', { folder_path: `model/u/${task.task_path}` }],
      ['/download-report', { task_dir: `model/u/${task.task_path}` }],
      ['/terminate-task', { task_id: task.task_id, username: 'u' }],
    ])
    assert.strictEqual(links.length, 1)
    assert(/^[^/\\]+\.zip$/.test(links[0]), `下載檔名不可含路徑：${links[0]}`)
  }
  calls.length = 0
  const vm = Object.assign(Object.create(component.methods), {
    modal: {}, $t: k => k, openModalNotification() {}, openModalFinishDelete() {},
    tasks: [{ ...NORMAL, selected: true }, { ...SYNTHETIC, selected: true },
      { ...NORMAL, task_id: 'r', task_path: 'r', selected: true, status: 'running' }],
  })
  await vm.deleteSelectedTask()
  assert.deepStrictEqual(calls, [['/delete-folders', { folder_path: 'model/u', folders: [NORMAL.task_path, SYNTHETIC.task_path] }]])
}
main().catch(e => { console.error(e); process.exit(1) })
