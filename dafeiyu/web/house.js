"use strict";

const main = document.querySelector("main");
const nav = document.querySelector("nav");
const notice = document.querySelector("#notice");
const identity = document.querySelector("#identity");
const base = location.pathname;
const date = new Intl.DateTimeFormat("zh-CN", {dateStyle: "long"});
const deadline = new Intl.DateTimeFormat("zh-CN", {dateStyle: "medium", timeStyle: "short"});
let page = "recent";
let generation = 0;

function el(tag, text, css) {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  if (css) node.className = css;
  return node;
}

function button(text, click, css) {
  const control = el("button", text, css);
  control.type = "button";
  control.addEventListener("click", click);
  return control;
}

function login(reason) {
  generation++;
  identity.textContent = "";
  nav.hidden = true;
  notice.textContent = "";
  const link = el("a", "用飞书登录", "login");
  link.href = base + "/login" + (page === "recent" ? "" : "?page=" + page);
  main.replaceChildren(el("h2", "群友请进"), el("p", reason), link);
}

async function api(path, data) {
  const response = await fetch(base + path, {
    method: data ? "POST" : "GET",
    headers: data && {"Content-Type": "application/json"},
    body: data && JSON.stringify(data),
    cache: "no-store"
  });
  if (response.status === 204) return;
  if (response.status === 401 || response.status === 403) {
    login(response.status === 401
      ? "登录后可以读本群日记、听梦境朗读，也可以参加征集。"
      : "暂时无法确认本群成员身份。请核对飞书账号后重试。");
    throw new Error();
  }
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(response.status === 409 && typeof error.detail === "string"
      ? error.detail : "操作未完成，请刷新后核对。");
  }
  return response.json();
}

async function save(control, path, data) {
  control.disabled = true;
  try {
    const result = await api(path, data);
    await show(page, result.message);
  } catch (error) {
    if (!nav.hidden) notice.textContent = error.message || "请检查网络后再试。";
  } finally {
    control.disabled = false;
  }
}

function stories(entries) {
  const section = el("section", "", "story");
  const titles = {dream: "梦境图鉴", diary: "日记本", recent: "最近的日记与梦"};
  section.append(el("h2", titles[page]));
  if (!entries.length) section.append(el("p", "本群还没有发布这一页的故事。", "quiet"));
  for (const entry of entries) {
    const article = el("article");
    const media = base + "/media/" + entry.id;
    const stamp = date.format(entry.ts * 1000);
    article.append(el("time", stamp + (entry.kind === "dream" ? " 的梦" : " 的日记")));
    if (entry.image) {
      const img = el("img");
      img.loading = "lazy";
      img.alt = "梦境插图";
      img.onerror = () => img.replaceWith(el("small", "插图暂时不可用"));
      img.src = media + "/image";
      article.append(img);
    }
    article.append(el("p", entry.text));
    if (entry.audio) {
      const audio = el("audio");
      audio.preload = "none";
      audio.controls = true;
      audio.setAttribute("aria-label", stamp + " 的朗读");
      audio.onerror = () => audio.replaceWith(el("small", "朗读暂时不可用，可继续阅读正文。"));
      audio.src = media + "/audio";
      article.append(audio);
    }
    section.append(article);
  }
  return section;
}

function works(list, compact = false) {
  const section = el("section");
  section.append(el("h2", "共同创作"));
  if (!list.length) section.append(el("p", "本群采用的名字和故事会在这里收录。", "quiet"));
  for (const item of list) {
    const article = el("article");
    article.append(el("h3", item.title), el("p", item.summary));
    section.append(article);
  }
  if (compact) section.append(button("翻阅作品", () => show("works")));
  return section;
}

function formFor(field, text, submit) {
  const form = el("form");
  const confirm = el("button", text, "save");
  confirm.type = "submit";
  field.required = true;
  form.append(field, confirm);
  form.onsubmit = event => {
    event.preventDefault();
    submit(confirm, field.value.trim());
  };
  return form;
}

function events(list, compact = false) {
  const section = el("section");
  section.append(el("h2", compact ? "本群征集" : "征集与投票"));
  if (!list.length) section.append(el("p", "目前没有可查看的活动。", "quiet"));
  for (const item of list) {
    const article = el("article");
    const naming = item.kind === "naming";
    const open = item.status === "open";
    const path = "/campaigns/" + item.id;
    const status = open ? deadline.format(item.deadline * 1000) + " 截止"
      : item.status === "review" ? "已截止，等待选定" : "已结束";
    article.append(el("h3", item.title), el("small", status + "，" + item.participants + " 人参与"));
    if (item.result) article.append(el("p", item.result, "result"));
    if (!compact) {
      if (item.mine) article.append(el("p", (naming ? "我的投稿　" : "我的选择　") + item.mine));
      if (open) {
        const field = el(naming ? "input" : "select");
        field.setAttribute("aria-label", naming ? "投稿名字" : "选择一项");
        if (naming) {
          field.maxLength = 40;
          field.placeholder = "写下你想到的名字";
        } else {
          field.add(new Option("请选择", ""));
          for (const choice of item.options) field.add(new Option(choice, choice));
        }
        field.value = item.mine;
        article.append(
          el("p", naming
            ? "提交即同意采用后在本群匿名公开。请勿填写个人信息。"
            : "每人一票，截止前可改选。全群只能看到统计结果。", "quiet"),
          formFor(field, item.mine ? "保存修改" : naming ? "提交名字" : "确认投票",
            (control, value) => save(control, path, {action: "submit", value}))
        );
      }
      if (item.mine && (open || naming)) {
        article.append(button(naming ? "撤回投稿" : "撤回投票", event => {
          if (confirm(naming ? "确定撤回这份投稿？已采用的内容也将停止使用。" : "确定撤回这张选票？")) {
            save(event.currentTarget, path, {action: "withdraw"});
          }
        }));
      }
    }
    section.append(article);
  }
  if (compact) section.append(button("查看活动和我的投稿", () => show("events")));
  return section;
}

function personal(data) {
  const section = el("section", "", "personal");
  section.append(el("h2", "本群偏好"), el("p", "这里的操作只对当前群生效。", "quiet"));
  const form = el("form");
  const prefs = {...data.preferences};
  for (const [key, label] of [
    ["no_credit", "日记和梦境里不要署我的名"],
    ["no_public", "不要把我的发言写进日记或梦境"],
    ["no_followup", "不要主动追问我的近况"]
  ]) {
    const input = el("input");
    input.type = "checkbox";
    input.checked = prefs[key];
    input.onchange = () => { prefs[key] = input.checked; };
    const line = el("label");
    line.append(input, label);
    form.append(line);
  }
  form.append(button("保存偏好", event => save(event.currentTarget, "/me", prefs), "save"));
  section.append(form, el("h2", "我的称呼与记忆"));
  if (data.pending) section.append(el("p", data.pending + " 条记录已停止使用，等待核对。", "quiet"));
  if (!data.facts.length) section.append(el("p", "还没有可查看的本人记录。", "quiet"));
  for (const {id, kind, version, text} of data.facts) {
    const article = el("article");
    const editor = el("details");
    const field = el("input");
    field.maxLength = 300;
    field.placeholder = "填写新的称呼或事实";
    field.setAttribute("aria-label", "更正内容");
    const update = (control, action, text = "") => {
      save(control, "/me", {id, kind, version, action, text});
    };
    editor.append(
      el("summary", "更正或停止使用"),
      el("p", "提交后立即停用旧记录。更正内容只供核对，不会发到群里。", "quiet"),
      formFor(field, "提交更正", (control, text) => update(control, "correct", text)),
      button("记错了，停止使用", event => update(event.currentTarget, "stop"))
    );
    if (kind === "fact") editor.append(button("这件事已结束", event => update(event.currentTarget, "ended")));
    article.append(el("small", kind === "alias" ? "称呼" : "记忆"), el("p", text), editor);
    section.append(article);
  }
  section.append(button("查看我的投稿", () => show("events")), button("退出登录", async () => {
    try {
      await api("/logout", {});
      login("已退出本群小屋。");
    } catch {
      notice.textContent = "退出未完成，请检查网络后重试。";
    }
  }));
  return section;
}

async function show(next, message = "") {
  const request = ++generation;
  page = next;
  notice.textContent = message;
  main.setAttribute("aria-busy", "true");
  for (const control of nav.children) {
    if (control.dataset.tab === next) control.setAttribute("aria-current", "page");
    else control.removeAttribute("aria-current");
  }
  try {
    const book = await api(next === "me" ? "/me" : "/book");
    if (request !== generation) return;
    identity.textContent = book.group + "　/　" + book.name;
    nav.hidden = false;
    if (next === "recent") {
      const layout = el("div", "", "layout");
      const side = el("aside");
      side.append(events(book.campaigns.slice(0, 2), true), works(book.works.slice(0, 2), true));
      layout.append(stories(book.entries.slice(0, 3)), side);
      main.replaceChildren(layout);
    } else if (next === "works") main.replaceChildren(works(book.works));
    else if (next === "events") main.replaceChildren(events(book.campaigns));
    else if (next === "me") main.replaceChildren(personal(book));
    else main.replaceChildren(stories(book.entries.filter(entry => entry.kind === next)));
  } catch {
    if (request === generation) main.replaceChildren(
      el("p", "没有读到这一页，请检查网络。"), button("重新加载", () => show(next))
    );
  } finally {
    if (request === generation || nav.hidden) main.removeAttribute("aria-busy");
  }
}

for (const control of nav.children) control.onclick = () => show(control.dataset.tab);
window.addEventListener("pageshow", event => { if (event.persisted) show("recent"); });
const section = location.hash.slice(1);
show([...nav.children].some(item => item.dataset.tab === section) ? section : "recent");
