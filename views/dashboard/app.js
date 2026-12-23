import { TEMPLATE, EMOTION_LABELS_TEMPLATE } from './template.js';
import { ImagePreviewClient } from './image_preview_client.js';
import { createSourceActions } from './source_actions.js';
import { createBatchReanalysis } from './batch_reanalysis.js';
import { formatItemOriginLabel } from './source_labels.js';
const { createApp, ref, reactive, computed, onMounted, onUnmounted, nextTick } = Vue;

const PLACEHOLDER = 'data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7';

function hashToColor(hash) {
    if (!hash) return '#1e2230';
    const num = parseInt(hash.slice(0, 6), 16) || 0;
    const h = num % 360;
    const s = 20 + (num % 15);
    const l = 15 + (num % 10);
    return `hsl(${h}, ${s}%, ${l}%)`;
}

const parseListField = (value) => {
    if (Array.isArray(value)) {
        return value.map((v) => String(v || '').trim()).filter(Boolean);
    }
    return String(value || '')
        .split(/[,，]/)
        .map((v) => v.trim())
        .filter(Boolean);
};


const emotionKeys = (item) => [...new Set(
    [item?.category, ...parseListField(item?.emotions)]
        .map((value) => String(value || '').trim()).filter(Boolean)
)];

const editedEmotionKeys = (form) => [...new Set([form.category, ...form.emotions].filter(Boolean))];

createApp({
    components: {
        EmotionLabels: {
            props: ['item', 'label', 'compact'],
            computed: {
                keys() { return emotionKeys(this.item); },
                visibleKeys() { return this.compact ? this.keys.slice(0, 2) : this.keys; },
                overflowCount() { return this.compact ? Math.max(0, this.keys.length - 2) : 0; },
            },
            template: EMOTION_LABELS_TEMPLATE,
        },
    },
    setup() {
        const activeSection = ref('library');
        const sidebarOpen = ref(false);
        const sidebarCollapsed = ref(false);
        const images = ref([]);
        const categories = ref([]);
        const stats = reactive({ total: 0, categories: 0, today: 0 });
        const setupInfo = ref(null);
        const loading = ref(true);
        const searchQuery = ref('');
        const selectedCategory = ref('');
        const selectedCharacter = ref('');
        const selectedLibrary = ref('');
        const libraries = reactive({ general: 0, favorites: 0, characters: 0, qq: 0, automatic: 0 });
        const automaticLimit = ref(100);
        const characters = ref([]);
        const unassignedCharacterCount = ref(0);
        const sortBy = ref('newest');
        const currentPage = ref(1);
        const pageSize = ref(24);
        const total = ref(0);
        const libraryCategoryTotal = ref(0);

        const pendingImages = ref([]);
        const pendingTotal = ref(0);
        const pendingCategoryTotal = ref(0);
        const pendingCategories = ref([]);
        const pendingStats = reactive({ pending: 0, capacity: 200, paused: false, queued: 0, processing: 0, failed: 0 });
        const pendingApproving = ref(new Set());
        let pendingPollTimer = null;
        let pendingPollStopped = false;
        const pendingStatusLabel = (item) => t('pages.dashboard.messages.analysis_' + item.review_status,
            ({ pending: 'Waiting for review', queued: 'Queued', processing: 'Analyzing', failed: 'Failed; retry available' })[item.review_status] || 'Waiting for review');
        const pendingQueuedMessage = (data) => data.queued
            ? ' ' + t('pages.dashboard.alerts.pending_queued', '{count} item(s) queued for background analysis.').replace('{count}', data.queued)
            : '';
        const hudHpPct = computed(() => `${Math.max(12, Math.min(100, Number(stats.total || 0)))}%`);
        const hudApPct = computed(() => {
            const cap = Number(pendingStats.capacity || 200) || 200;
            return `${Math.max(8, Math.min(100, (Number(pendingStats.pending || 0) / cap) * 100))}%`;
        });
        const hudXpPct = computed(() => `${Math.max(8, Math.min(100, Number(stats.today || 0) * 12))}%`);
        const pendingLoading = ref(false);
        const pendingSearchQuery = ref('');
        const pendingCategory = ref('');
        const pendingCurrentPage = ref(1);
        const pendingPageSize = ref(24);
        let pendingFetchLock = false;
        const bridge = window.AstrBotPluginView;
        const imagePreviewClient = new ImagePreviewClient(
            (path, params) => bridge.apiGet(path, params),
            { maxConcurrent: 4 },
        );
        const localeVersion = ref(0);

        const getLocale = () => {
            const locale = String(bridge?.getLocale?.() || bridge?.getContext?.()?.locale || 'en-US').trim();
            return locale || 'en-US';
        };

        const resolveUiLocale = () => (getLocale().toLowerCase().startsWith('zh') ? 'zh-CN' : 'en-US');

        const getByPath = (source, key) => {
            if (!source || typeof source !== 'object' || !key) return undefined;
            return String(key).split('.').reduce((current, part) => {
                if (!current || typeof current !== 'object' || !(part in current)) return undefined;
                return current[part];
            }, source);
        };

        const t = (key, fallback) => {
            localeVersion.value;
            const locale = resolveUiLocale();
            const messages = bridge?.getI18n?.() || bridge?.getContext?.()?.i18n || {};
            const bundles = [messages?.[locale], messages?.[String(locale).replace('_', '-')], messages];
            if (locale === 'zh-CN') bundles.push(messages?.['zh-CN']);
            else bundles.push(messages?.['en-US']);
            for (const bundle of bundles) {
                const value = getByPath(bundle, key);
                if (typeof value === 'string' && value) return value;
            }
            return fallback;
        };

        const updateDocumentMeta = () => {
            document.documentElement.lang = getLocale();
            document.title = t('pages.dashboard.title', 'Sticker Dashboard');
        };

        const getHealthText = (status) => {
            if (status === 'ok') return t('pages.dashboard.health.ok', 'Healthy');
            if (status === 'slow') return t('pages.dashboard.health.slow', 'Slow');
            if (status === 'error') return t('pages.dashboard.health.error', 'Error');
            return t('pages.dashboard.health.checking', 'Checking');
        };

        const updatePageSize = () => {
            const w = window.innerWidth;
            const h = window.innerHeight;
            const isMobile = w < 768;
            const gap = isMobile ? 8 : 14;
            const sidebarWidth = isMobile ? 0 : (sidebarCollapsed.value ? 72 : 212);
            const chromeX = isMobile ? 32 : 64;
            const availableWidth = Math.max(200, w - sidebarWidth - chromeX);

            const targetCols = isMobile
                ? (w < 400 ? 3 : 4)
                : w < 1024 ? 5 : w < 1280 ? 6 : w < 1600 ? 8 : 10;
            const minSlot = isMobile ? 80 : 100;
            const maxSlot = isMobile ? 150 : 220;
            const slot = Math.max(
                minSlot,
                Math.min(maxSlot, Math.floor((availableWidth - gap * (targetCols - 1)) / targetCols)),
            );
            document.documentElement.style.setProperty('--slot-size', `${slot}px`);

            const headerHeight = isMobile ? 100 : 72;
            const toolbarHeight = 70;
            const paginationHeight = 56;
            const availableHeight = Math.max(180, h - headerHeight - toolbarHeight - paginationHeight);
            const rows = Math.max(2, Math.floor((availableHeight + gap) / (slot + gap)));
            pageSize.value = targetCols * Math.max(2, Math.floor(rows * 0.75));
            pendingPageSize.value = targetCols * Math.max(2, rows - 1);
        };

        const previewOpen = ref(false);
        const previewItem = ref(null);
        const previewSource = ref('library');
        const isEditing = ref(false);
        const savingEdit = ref(false);
        const newEditEmotion = ref('');
        const newEditTag = ref('');
        const newEditScene = ref('');
        const editForm = reactive({ category: '', emotions: [], tags: '', scene: '', desc: '', overlay_text: '', character: '', scope_mode: 'public' });
        const vlmReanalysisLoading = ref(false);
        const vlmReanalysisApplying = ref(false);
        const vlmReanalysisError = ref('');
        const vlmReanalysisResult = ref(null);

        // 审核区编辑弹窗状态
        const pendingEditOpen = ref(false);
        const pendingEditId = ref(null);
        const pendingEditForm = reactive({
            hash: '',
            category: '',
            scope_mode: 'public',
            desc: '',
            tagsText: '',
            scenesText: '',
            overlay_text: '',
            character: '',
        });

        const isBatchMode = ref(false);
        const selectedImages = ref(new Set());
        const contextMenu = reactive({ open: false, x: 0, y: 0, img: null });
        const batchMoveOpen = ref(false);
        const batchTargetCategory = ref('');
        const batchScopeOpen = ref(false);
        const batchScopeMode = ref('public');
        const batchCharacterOpen = ref(false);
        const batchTargetCharacter = ref('');
        const charactersOpen = ref(false);
        const personaIds = ref([]);
        const personaIsolation = ref(false);
        const personaMapping = ref({});
        const personaSelections = reactive({});
        const personaBindingBusy = ref(false);
        const personaBindingError = ref('');
        const newCharacter = reactive({ key: '', name: '' });
        const addingCharacter = ref(false);
        const deletingCharacterKey = ref('');

        const uploadOpen = ref(false);
        const uploading = ref(false);
        const uploadFile = ref(null);
        const uploadPreviewUrl = ref(null);
        const uploadError = ref(null);
        const confirmOpen = ref(false);
        const confirmMessage = ref('');
        let confirmResolve = null;
        const showConfirm = (msg) => new Promise((resolve) => {
            confirmMessage.value = msg;
            confirmOpen.value = true;
            confirmResolve = resolve;
        });
        const onConfirmYes = () => { confirmOpen.value = false; confirmResolve?.(true); };
        const onConfirmNo = () => { confirmOpen.value = false; confirmResolve?.(false); };

        const promptOpen = ref(false);
        const promptMessage = ref('');
        const promptValue = ref('');
        let promptResolve = null;
        const showPrompt = (msg, initialValue = '') => new Promise((resolve) => {
            promptMessage.value = msg;
            promptValue.value = initialValue;
            promptOpen.value = true;
            promptResolve = resolve;
        });
        const onPromptOk = () => {
            promptOpen.value = false;
            promptResolve?.(promptValue.value);
            promptResolve = null;
        };
        const onPromptCancel = () => {
            promptOpen.value = false;
            promptResolve?.(null);
            promptResolve = null;
        };
        const toastOpen = ref(false);
        const toastMessage = ref('');
        const toastType = ref('info');
        let toastTimer = null;
        const showAlert = (msg, type = 'info') => {
            toastMessage.value = msg;
            toastType.value = ['success', 'error', 'info'].includes(type) ? type : 'info';
            toastOpen.value = true;
            clearTimeout(toastTimer);
            toastTimer = setTimeout(() => { toastOpen.value = false; }, 3000);
        };
        const uploadForm = reactive({ emotion: '', tags: '', scene: '', desc: '', overlay_text: '', character: '' });
        const availableEmotions = ref([]);
        const analysisScenes = ref([]);

        const batchUploadOpen = ref(false);
        const batchUploading = ref(false);
        const batchFolderMode = ref(false);
        const batchDragActive = ref(false);
        const batchFiles = ref([]);
        const batchPreviews = ref([]);
        const batchUploadError = ref(null);
        const batchUploadForm = reactive({ emotion: '', autoAnalyze: false, character: '' });
        const batchTaskId = ref(null);
        const batchTaskStatus = ref(null);
        const batchTaskTotal = ref(0);
        const batchTaskProcessed = ref(0);
        const batchTaskSuccess = ref(0);
        const batchTaskFailed = ref(0);
        let batchPollInterval = null;

        // 外部表情包源状态
        const sourceOpen = ref(false);
        const sourceLoading = ref(false);
        const sourceList = ref([]);
        const sourceInspection = ref(null);
        const sourceSelected = ref(null);
        const sourceFile = ref(null);
        const sourceUploadedPath = ref('');
        const sourceError = ref('');
        const sourceCategoryMap = reactive({});
        const sourceForm = reactive({
            endpoint: '',
            github: '',
            review: false,
            auto_analyze: false,
            scope_mode: 'public',
            origin_target: '',
            assign_character: false,
            character: '',
        });
        const sourceDefaults = ref({
            enabled: true,
            review: false,
            review_forced: false,
            allow_http: false,
            max_items: 2000,
        });
        const sourceJob = ref(null);
        let sourceDefaultsApplied = false;
        let imgObserver = null;

        const observeImages = () => {
            if (!imgObserver) return;
            document.querySelectorAll('[data-hash]').forEach((el) => {
                if (!el.dataset.observed) {
                    el.dataset.observed = 'true';
                    imgObserver.observe(el);
                }
            });
        };

        const parseSceneList = (rawText) => {
            if (!rawText) return [];
            const seen = new Set();
            return String(rawText)
                .split(/[，,、;；\n\t]+/)
                .map((item) => item.trim())
                .filter((item) => {
                    if (!item || seen.has(item)) return false;
                    seen.add(item);
                    return true;
                });
        };

        const toggleScene = (scene) => {
            const sceneList = parseSceneList(uploadForm.scene);
            if (sceneList.includes(scene)) {
                uploadForm.scene = sceneList.filter((item) => item !== scene).join(', ');
                return;
            }
            uploadForm.scene = [...sceneList, scene].join(', ');
        };

        const isSceneSelected = (scene) => parseSceneList(uploadForm.scene).includes(scene);

        const formatOriginTarget = (target) => {
            const raw = String(target || '').trim();
            if (!raw) return t('pages.dashboard.messages.origin_unset', 'Not recorded');
            if (raw.startsWith('group:')) return `${t('pages.dashboard.messages.origin_group', 'Group')} ${raw.slice(6)}`;
            if (raw.startsWith('user:')) return `${t('pages.dashboard.messages.origin_user', 'User')} ${raw.slice(5)}`;
            return raw;
        };
        const formatItemOrigin = (item) => formatItemOriginLabel(item, formatOriginTarget, t);

        const getScopeLabel = (scopeMode) => (
            String(scopeMode || 'public').toLowerCase() === 'local'
                ? t('pages.dashboard.scope.local', 'Local only')
                : t('pages.dashboard.scope.public', 'Public')
        );

        const normalizeCategories = (rawCategories) => {
            if (Array.isArray(rawCategories)) {
                return rawCategories
                    .map((cat) => {
                        if (cat && typeof cat === 'object') {
                            const key = String(cat.key || cat.name || '').trim();
                            return key ? {
                                key,
                                name: String(cat.name || key),
                                count: Number(cat.count || 0),
                            } : null;
                        }
                        const key = String(cat || '').trim();
                        return key ? { key, name: key, count: 0 } : null;
                    })
                    .filter(Boolean);
            }
            if (rawCategories && typeof rawCategories === 'object') {
                return Object.entries(rawCategories).map(([key, count]) => ({
                    key,
                    name: key,
                    count: Number(count || 0),
                }));
            }
            return [];
        };

        const getCategoryName = (key) => {
            const categoryKey = String(key || '').trim();
            if (!categoryKey) return t('pages.dashboard.messages.analysis_unanalysed', 'Waiting for analysis');
            const category = [...categories.value, ...pendingCategories.value]
                .find((item) => item.key === categoryKey);
            return category?.name || categoryKey;
        };

        const emotionsOpen = ref(false);
        const newEmotion = reactive({ key: '', name: '', desc: '' });
        const addingEmotion = ref(false);
        const deletingEmotionKey = ref('');

        let searchTimeout = null;

        const THEME_STORAGE_KEY = 'stealer_theme_mode';
        const VIEW_STORAGE_KEY = 'stealer_view_mode';
        const SIDEBAR_STORAGE_KEY = 'stealer_sidebar_mode';
        const readStored = (key) => {
            try { return localStorage.getItem(key); } catch (e) { return null; }
        };
        const writeStored = (key, value) => {
            try { localStorage.setItem(key, value); } catch (e) { /* 私密模式等场景忽略 */ }
        };

        const THEME_OPTIONS = [
            { value: 'auto', key: 'auto', fallback: 'Follow host', group: 'original' },
            { value: 'dark', key: 'dark', fallback: 'Night', swatch: '#0a0b0f,#9fb6ff', group: 'original' },
            { value: 'light', key: 'light', fallback: 'Day', swatch: '#f6f4ee,#c15f3c', group: 'original' },
            { value: 'minecraft', key: 'minecraft', fallback: 'Minecraft', swatch: '#1e1e1f,#3c8527', group: 'game' },
            { value: 'fallout', key: 'fallout', fallback: 'Fallout 4', swatch: '#031409,#18ff62', group: 'game' },
            { value: 'bili', key: 'bili', fallback: 'Bili Style', swatch: '#f1f2f3,#fb7299', group: 'special' },
        ];
        const originalThemeOptions = computed(() => THEME_OPTIONS.filter((o) => o.group === 'original'));
        const gameThemeOptions = computed(() => THEME_OPTIONS.filter((o) => o.group === 'game'));
        const specialThemeOptions = computed(() => THEME_OPTIONS.filter((o) => o.group === 'special'));
        const resolveThemeValue = (raw) => {
            return THEME_OPTIONS.some((o) => o.value === raw) ? raw : 'auto';
        };
        const hostThemeFromQuery = (() => {
            try {
                const q = new URLSearchParams(location.search).get('theme');
                return q === 'light' || q === 'dark' ? q : null;
            } catch (e) { /* ignore */ }
            return null;
        })();
        // AstrBot 会始终附加 ?theme=dark/light。它只代表宿主当前明暗状态，
        // 不能当作用户选择，否则每次重开页面都会压过已保存主题。
        const themeMode = ref(resolveThemeValue(readStored(THEME_STORAGE_KEY) || 'auto'));
        const contextIsDark = ref(hostThemeFromQuery !== 'light');
        const hostTheme = computed(() => contextIsDark.value ? 'dark' : 'light');
        const effectiveTheme = computed(() => themeMode.value === 'auto' ? hostTheme.value : themeMode.value);
        const applyTheme = () => {
            const root = document.documentElement;
            const theme = effectiveTheme.value;
            const usesHostWallpaper = window.parent !== window && (theme === 'dark' || theme === 'light');
            root.setAttribute('data-theme', theme);
            root.dataset.hostTheme = hostTheme.value;
            root.dataset.hostWallpaper = usesHostWallpaper ? 'on' : 'off';
        };
        let preferenceWriteQueue = Promise.resolve();
        const persistPrefs = (patch) => {
            preferenceWriteQueue = preferenceWriteQueue
                .catch(() => undefined)
                .then(() => bridge.apiPost('prefs', patch))
                .catch(() => undefined); // 无后端时仍走 localStorage
            return preferenceWriteQueue;
        };
        let themePreferenceRevision = 0;
        const setThemeMode = (mode, persist = true) => {
            if (!THEME_OPTIONS.some((o) => o.value === mode)) return;
            if (persist) themePreferenceRevision += 1;
            themeMode.value = mode;
            writeStored(THEME_STORAGE_KEY, mode);
            applyTheme();
            nextTick(observeImages);
            if (persist) persistPrefs({ theme: mode });
        };
        const themePickerOpen = ref(false);
        const closeThemePicker = () => { themePickerOpen.value = false; };

        // ── 辐射 4（Pip-Boy 3000 Mk IV）与 我的世界（背包 / 基岩商城）独立布局状态 ──
        const isFalloutTheme = computed(() => effectiveTheme.value === 'fallout');
        const isMinecraftTheme = computed(() => effectiveTheme.value === 'minecraft');

        const foTab = ref('inv');
        const foPhosphor = ref('green');
        const foFocusedHash = ref('');
        const FO_PHOSPHOR_MODES = ['green', 'amber', 'cyan'];
        const setFoPhosphor = (mode) => {
            if (FO_PHOSPHOR_MODES.includes(mode)) foPhosphor.value = mode;
        };
        const cycleFoPhosphor = () => {
            const idx = FO_PHOSPHOR_MODES.indexOf(foPhosphor.value);
            foPhosphor.value = FO_PHOSPHOR_MODES[(idx + 1) % FO_PHOSPHOR_MODES.length];
        };
        const foInspectItem = computed(() => {
            if (foTab.value === 'data') {
                const list = pendingImages.value || [];
                return list.find((i) => i.hash === foFocusedHash.value) || list[0] || null;
            }
            const list = images.value || [];
            return list.find((i) => i.hash === foFocusedHash.value) || list[0] || null;
        });

        const mcHeroIndex = ref(0);
        const mcTotalPages = computed(() => Math.max(1, Math.ceil((total.value || 0) / (pageSize.value || 1))));
        const mcPendingTotalPages = computed(() => Math.max(1, Math.ceil((pendingTotal.value || 0) / (pendingPageSize.value || 1))));
        const mcHeroSlides = computed(() => (
            [...(images.value || [])].sort((a, b) => (b.use_count || 0) - (a.use_count || 0)).slice(0, 3)
        ));
        const mcFeaturedItem = computed(() => {
            const slides = mcHeroSlides.value;
            if (!slides.length) return null;
            return slides[mcHeroIndex.value % slides.length] || slides[0];
        });
        const stepMcHero = (delta) => {
            const count = mcHeroSlides.value.length || 1;
            mcHeroIndex.value = (mcHeroIndex.value + delta + count) % count;
            nextTick(observeImages);
        };

        // ── B 站风信息流布局状态 ──
        const isBiliTheme = computed(() => effectiveTheme.value === 'bili');
        const biliHeaderScrolled = ref(false);
        const biliShowBackTop = ref(false);
        const biliMoreOpen = ref(false);
        const biliSearchOpen = ref(false);
        let biliScrollRaf = 0;
        const onBiliScroll = () => {
            if (biliScrollRaf) return;
            biliScrollRaf = requestAnimationFrame(() => {
                biliScrollRaf = 0;
                biliHeaderScrolled.value = window.scrollY > 12;
                biliShowBackTop.value = window.scrollY > 600;
            });
        };
        const biliBannerIndex = ref(0);
        let biliBannerTimer = null;
        const nextBiliBanner = () => {
            biliBannerIndex.value = (biliBannerIndex.value + 1) % 3;
        };
        const biliTab = ref('recommend');
        const biliHeroIndex = ref(0);
        const biliPool = computed(() => (
            [...(images.value || [])].sort((a, b) => (b.use_count || 0) - (a.use_count || 0))
        ));
        const biliHeroSlides = computed(() => biliPool.value.slice(0, 3));
        const biliHot = computed(() => biliPool.value.slice(3, 7));
        const biliRank = computed(() => biliPool.value.slice(0, 5));
        const biliRecent = computed(() => (
            [...(images.value || [])]
                .sort((a, b) => (b.created_at || 0) - (a.created_at || 0))
                .slice(0, 3)
        ));
        const biliHotKeywords = computed(() => (categories.value || []).slice(0, 8));
        const biliPages = computed(() => {
            const pages = Math.max(1, Math.ceil((total.value || 0) / (pageSize.value || 1)));
            const start = Math.max(1, Math.min((currentPage.value || 1) - 2, pages - 4));
            const end = Math.min(pages, start + 4);
            const list = [];
            for (let i = start; i <= end; i += 1) list.push(i);
            return list;
        });
        const pendingPages = computed(() => {
            const pages = Math.max(1, Math.ceil((pendingTotal.value || 0) / (pendingPageSize.value || 1)));
            const start = Math.max(1, Math.min((pendingCurrentPage.value || 1) - 2, pages - 4));
            const end = Math.min(pages, start + 4);
            const list = [];
            for (let i = start; i <= end; i += 1) list.push(i);
            return list;
        });
        const scrollBiliFeed = () => {
            setTimeout(() => scrollBiliTo('bili-library'), 120);
        };
        const goBiliPage = (n) => {
            if (n === currentPage.value) return;
            fetchImages(n);
            scrollBiliFeed();
        };
        const submitBiliSearch = () => {
            biliSearchOpen.value = false;
            fetchImages(1);
            scrollBiliFeed();
        };
        const quickBiliSearch = (cat) => {
            biliSearchOpen.value = false;
            searchQuery.value = cat.name || '';
            fetchImages(1);
            scrollBiliFeed();
        };
        const scrollBiliTop = () => {
            window.scrollTo({ top: 0, behavior: 'smooth' });
        };
        const closeBiliPopovers = (event) => {
            const target = event.target;
            if (!(target instanceof Element)) return;
            if (!target.closest('.search')) biliSearchOpen.value = false;
            if (!target.closest('.nav-more-wrap')) biliMoreOpen.value = false;
        };
        // 顶栏「历史 / 创作中心」面板
        const biliPanelOpen = ref(false);
        const biliPanelType = ref('studio');
        const biliHistory = ref([]);
        const biliHistoryLoading = ref(false);
        const openBiliStudio = () => {
            biliPanelType.value = 'studio';
            biliPanelOpen.value = true;
        };
        const closeBiliPanel = () => { biliPanelOpen.value = false; };
        const openBiliHistory = async () => {
            biliPanelType.value = 'history';
            biliPanelOpen.value = true;
            biliHistoryLoading.value = true;
            try {
                const res = await apiFetch('api/images?page=1&size=12&sort=last_used');
                const data = await res.json();
                biliHistory.value = (data.images || []).filter((img) => img.last_used_at);
                biliHistory.value.forEach((img) => { if (img.hash) loadImageData(img.hash); });
            } catch (e) {
                biliHistory.value = [];
            } finally {
                biliHistoryLoading.value = false;
            }
        };
        const openBiliHistoryItem = (img) => {
            biliPanelOpen.value = false;
            openPreview(img);
        };
        const nextBiliHero = () => {
            const count = biliHeroSlides.value.length || 1;
            biliHeroIndex.value = (biliHeroIndex.value + 1) % count;
        };
        const prevBiliHero = () => {
            const count = biliHeroSlides.value.length || 1;
            biliHeroIndex.value = (biliHeroIndex.value - 1 + count) % count;
        };
        const goBiliLibrary = (library) => {
            selectedLibrary.value = library || '';
            selectedCharacter.value = '';
            selectedCategory.value = '';
            biliTab.value = 'recommend';
            biliHeroIndex.value = 0;
            switchSection('library');
            scrollBiliFeed();
        };
        const goBiliFavorites = () => {
            selectedLibrary.value = 'favorites';
            selectedCategory.value = '';
            biliTab.value = 'fav';
            switchSection('library');
            scrollBiliFeed();
        };
        const goBiliAll = () => {
            selectedLibrary.value = '';
            selectedCategory.value = '';
            selectedCharacter.value = '';
            sortBy.value = 'newest';
            biliTab.value = 'recommend';
            switchSection('library');
            scrollBiliFeed();
        };
        const goBiliHot = () => {
            selectedLibrary.value = '';
            selectedCategory.value = '';
            sortBy.value = 'most_used';
            biliTab.value = 'used';
            switchSection('library');
            scrollBiliFeed();
        };
        const setBiliTab = (tab) => {
            biliTab.value = tab;
            if (tab === 'fav') {
                goBiliFavorites();
                return;
            }
            selectedLibrary.value = '';
            if (tab === 'used') {
                sortBy.value = 'most_used';
            } else {
                sortBy.value = 'newest';
            }
            switchSection('library');
            scrollBiliFeed();
        };
        const scrollBiliTo = (id) => {
            const el = document.getElementById(id);
            if (el) {
                el.scrollIntoView({ behavior: 'smooth', block: 'start' });
                return;
            }
            if (activeSection.value !== 'library') {
                switchSection('library');
                setTimeout(() => {
                    const target = document.getElementById(id);
                    if (target) target.scrollIntoView({ behavior: 'smooth', block: 'start' });
                }, 450);
            }
        };

        const viewMode = ref(readStored(VIEW_STORAGE_KEY) === 'list' ? 'list' : 'grid');
        sidebarCollapsed.value = readStored(SIDEBAR_STORAGE_KEY) === 'collapsed';
        const setViewMode = (mode, persist = true) => {
            viewMode.value = mode === 'list' ? 'list' : 'grid';
            writeStored(VIEW_STORAGE_KEY, viewMode.value);
            if (persist) persistPrefs({ view: viewMode.value });
        };
        const setSidebarCollapsed = (collapsed, persist = true) => {
            sidebarCollapsed.value = Boolean(collapsed);
            const mode = sidebarCollapsed.value ? 'collapsed' : 'expanded';
            writeStored(SIDEBAR_STORAGE_KEY, mode);
            if (persist) persistPrefs({ sidebar: mode });
        };
        const toggleSidebarCollapsed = () => setSidebarCollapsed(!sidebarCollapsed.value);
        const loadDashboardPrefs = async () => {
            const requestRevision = themePreferenceRevision;
            try {
                const data = await bridge.apiGet('prefs');
                if (!data || data.success === false) return;
                // 服务端统一处理“页面偏好 / 配置默认”的优先级；localStorage 只负责
                // 首屏和 API 不可用时兜底。请求期间用户刚点选的主题不得被旧响应覆盖。
                if (data.theme && requestRevision === themePreferenceRevision) {
                    setThemeMode(resolveThemeValue(data.theme), false);
                }
                if (data.view === 'list' || data.view === 'grid') {
                    viewMode.value = data.view;
                    writeStored(VIEW_STORAGE_KEY, data.view);
                }
                if (data.sidebar === 'collapsed' || data.sidebar === 'expanded') {
                    setSidebarCollapsed(data.sidebar === 'collapsed', false);
                }
            } catch (e) { /* 保留 localStorage */ }
        };

        // 分类 accent 色：内置情绪各分配固定色相，自定义分类按 key 哈希
        const CATEGORY_HUES = {
            happy: 45, sad: 215, angry: 2, shy: 330, surprised: 52, troll: 285,
            cry: 225, confused: 200, embarrassed: 18, love: 340, disgust: 90,
            fear: 265, excitement: 30, tired: 195, sigh: 210, thank: 140, dumb: 275, other: 220,
        };
        const hashHue = (text) => {
            let h = 0;
            for (const ch of String(text)) h = (h * 31 + ch.codePointAt(0)) % 360;
            return h;
        };
        const catAccent = (key) => {
            const cleanKey = String(key || '').trim();
            if (!cleanKey || cleanKey === '__favorite__') return {};
            const hue = CATEGORY_HUES[cleanKey] ?? hashHue(cleanKey);
            const isLightFamily = effectiveTheme.value === 'light' || effectiveTheme.value === 'bili';
            const isWarmYellow = hue >= 35 && hue <= 85;
            const light = isLightFamily ? (isWarmYellow ? 29 : 38) : 68;
            const sat = isLightFamily ? (isWarmYellow ? 74 : 62) : 64;
            return {
                '--cat-accent': `hsl(${hue}, ${sat}%, ${light}%)`,
                '--cat-accent-soft': `hsla(${hue}, ${sat}%, ${light}%, ${isLightFamily ? 0.13 : 0.16})`,
            };
        };

        // 预览大图缩放 / 拖拽
        const previewZoom = ref(1);
        const previewPanX = ref(0);
        const previewPanY = ref(0);
        const isPanning = ref(false);
        let panStartX = 0, panStartY = 0, panBaseX = 0, panBaseY = 0;
        const clampZoom = (z) => Math.min(8, Math.max(1, z));
        const resetPreviewZoom = () => {
            previewZoom.value = 1;
            previewPanX.value = 0;
            previewPanY.value = 0;
            isPanning.value = false;
        };
        const previewTransform = computed(() => (
            `translate(${previewPanX.value}px, ${previewPanY.value}px) scale(${previewZoom.value})`
        ));
        const onPreviewWheel = (e) => {
            e.preventDefault();
            const next = clampZoom(previewZoom.value * (e.deltaY < 0 ? 1.15 : 1 / 1.15));
            if (next === 1) { previewPanX.value = 0; previewPanY.value = 0; }
            previewZoom.value = next;
        };
        const onPanMove = (e) => {
            if (!isPanning.value) return;
            previewPanX.value = panBaseX + (e.clientX - panStartX);
            previewPanY.value = panBaseY + (e.clientY - panStartY);
        };
        const endPan = () => {
            isPanning.value = false;
            window.removeEventListener('mousemove', onPanMove);
            window.removeEventListener('mouseup', endPan);
        };
        const startPan = (e) => {
            if (previewZoom.value <= 1 || e.button !== 0) return;
            e.preventDefault();
            isPanning.value = true;
            panStartX = e.clientX;
            panStartY = e.clientY;
            panBaseX = previewPanX.value;
            panBaseY = previewPanY.value;
            window.addEventListener('mousemove', onPanMove, { passive: true });
            window.addEventListener('mouseup', endPan);
        };
        const toggleZoom = () => {
            if (previewZoom.value > 1) resetPreviewZoom();
            else previewZoom.value = 2.5;
        };

        // 审核区键盘焦点（A 通过 / R 拒绝 / B 拒绝+拉黑 / E 编辑）
        const focusedPendingId = ref(null);
        const movePendingFocus = (dir) => {
            const list = pendingImages.value;
            if (!list.length) return;
            const idx = list.findIndex((i) => i.id === focusedPendingId.value);
            const next = idx < 0
                ? (dir > 0 ? 0 : list.length - 1)
                : Math.min(list.length - 1, Math.max(0, idx + dir));
            focusedPendingId.value = list[next].id;
            nextTick(() => {
                document.querySelector(`[data-pending-id="${list[next].id}"]`)
                    ?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
            });
        };

        const imageDataUrls = reactive({});
        const originalDataUrls = reactive({});

        const loadImageData = async (hash) => {
            if (!hash || imageDataUrls[hash]) return;
            const data = await imagePreviewClient.loadThumbnail(hash);
            if (data && data.url) {
                imageDataUrls[hash] = data.url;
            }
        };

        const placeMcTooltip = (event) => {
            const slot = event.currentTarget;
            if (!(slot instanceof HTMLElement) || viewMode.value === 'list') return;
            if (document.documentElement.getAttribute('data-theme') !== 'minecraft') return;
            const grid = slot.closest('.inventory-grid');
            const tip = slot.querySelector('.item-info');
            if (!grid || !tip) return;
            slot.classList.remove('tooltip-below', 'tooltip-start', 'tooltip-end');
            const slotRect = slot.getBoundingClientRect();
            const gridRect = grid.getBoundingClientRect();
            const pad = 8;
            const tipH = Math.max(tip.offsetHeight, 44);
            const tipW = Math.max(tip.offsetWidth, 96);
            if (slotRect.top - gridRect.top < tipH + pad) {
                slot.classList.add('tooltip-below');
            }
            const midX = slotRect.left + slotRect.width / 2;
            if (midX - tipW / 2 < gridRect.left + pad) {
                slot.classList.add('tooltip-start');
            } else if (midX + tipW / 2 > gridRect.right - pad) {
                slot.classList.add('tooltip-end');
            }
        };
        const onItemSlotEnter = (event) => {
            placeMcTooltip(event);
        };

        const originalCache = imagePreviewClient.originalCache;
        const previewLoading = ref(false);

        const pruneOriginalUrls = (keepHash = '') => {
            for (const hash of Object.keys(originalDataUrls)) {
                if (hash !== keepHash && !originalCache.has(hash)) delete originalDataUrls[hash];
            }
        };

        const loadOriginalImage = async (hash) => {
            if (!hash) return null;
            const cached = originalCache.get(hash);
            if (cached) {
                originalDataUrls[hash] = cached;
                return cached;
            }
            if (originalDataUrls[hash]) return originalDataUrls[hash];
            const data = await imagePreviewClient.loadOriginal(hash);
            if (data && data.url) {
                originalDataUrls[hash] = data.url;
                pruneOriginalUrls(hash);
                return data.url;
            }
            return null;
        };

        const requestOriginalForPreview = (hash) => {
            if (!hash) {
                previewLoading.value = false;
                return;
            }
            if (originalDataUrls[hash] || originalCache.has(hash)) {
                loadOriginalImage(hash);
                previewLoading.value = false;
                return;
            }
            previewLoading.value = true;
            loadOriginalImage(hash).finally(() => {
                if (previewItem.value?.hash === hash) previewLoading.value = false;
            });
        };

        const downloadImage = async (item) => {
            if (!item?.hash) return;
            if (!originalDataUrls[item.hash] && !originalCache.has(item.hash)) {
                await loadOriginalImage(item.hash);
            }
            const dataUrl = originalDataUrls[item.hash] || originalCache.get(item.hash) || imageDataUrls[item.hash];
            if (!dataUrl) return;
            const a = document.createElement('a');
            a.href = dataUrl;
            a.download = (item.desc || item.hash) + '.png';
            a.click();
        };

        const fileToBase64 = (file) => new Promise((resolve, reject) => {
            const reader = new FileReader();
            reader.onload = () => resolve(reader.result);
            reader.onerror = reject;
            reader.readAsDataURL(file);
        });

        const apiFetch = async (url, options = {}) => {
            const urlStr = String(url).replace(/^\/?api\//, '');
            const [path, queryString] = urlStr.split('?');
            const endpoint = path.replace(/\/$/, '');

            const params = {};
            if (queryString) {
                const sp = new URLSearchParams(queryString);
                for (const [k, v] of sp) { params[k] = v; }
            }

            const method = (options.method || 'GET').toUpperCase();
            let body = options.body;

            try {
                let data;

                if (method === 'POST' || method === 'PUT' || method === 'DELETE') {
                    if (body instanceof FormData) {
                        const file = body.get('file');
                        if (file instanceof File) {
                            data = await bridge.upload(endpoint, file);
                        } else {
                            const json = {};
                            const fileEntries = [];
                            for (const [k, v] of body.entries()) {
                                if (v instanceof File) {
                                    fileEntries.push({ key: k, file: v });
                                } else {
                                    json[k] = v;
                                }
                            }
                            if (fileEntries.length > 0) {
                                json._files = await Promise.all(
                                    fileEntries.map(async (entry) => ({
                                        key: entry.key,
                                        name: entry.file.name,
                                        base64: await fileToBase64(entry.file),
                                    }))
                                );
                            }
                            data = await bridge.apiPost(endpoint, json);
                        }
                    } else {
                        if (typeof body === 'string') {
                            try { body = JSON.parse(body); } catch (e) { }
                        }
                        data = await bridge.apiPost(endpoint, body || {});
                    }
                } else {
                    data = await bridge.apiGet(endpoint, Object.keys(params).length ? params : undefined);
                }

                return {
                    ok: true,
                    status: 200,
                    json: async () => data,
                    text: async () => (typeof data === 'string' ? data : JSON.stringify(data)),
                };
            } catch (e) {
                return {
                    ok: false,
                    status: 500,
                    json: async () => { throw e; },
                    text: async () => e.message,
                };
            }
        };

        const resetSourceCategoryMap = (inspection = null) => {
            Object.keys(sourceCategoryMap).forEach((key) => delete sourceCategoryMap[key]);
            const known = new Set(categories.value.map((item) => item.key));
            for (const key of inspection?.categories || []) {
                sourceCategoryMap[key] = known.has(key) ? key : '';
            }
        };

        const fetchSources = async () => {
            sourceLoading.value = true;
            try {
                const res = await apiFetch('api/sources');
                const data = await res.json();
                if (!data?.success) throw new Error(data?.error || 'Failed to load sources');
                sourceList.value = Array.isArray(data.sources) ? data.sources : [];
                if (data.defaults && typeof data.defaults === 'object') {
                    sourceDefaults.value = { ...sourceDefaults.value, ...data.defaults };
                    if (!sourceDefaultsApplied) {
                        sourceForm.review = !!sourceDefaults.value.review;
                        sourceDefaultsApplied = true;
                    }
                }
            } catch (e) {
                sourceError.value = e.message || String(e);
            } finally {
                sourceLoading.value = false;
            }
        };

        const openSourceModal = async () => {
            sourceOpen.value = true;
            sourceError.value = '';
            sourceDefaultsApplied = false;
            await fetchSources();
        };

        const closeSourceModal = () => {
            sourceOpen.value = false;
            sourceActions.stopPolling();
        };

        const applySourceInspection = (inspection, selected = null) => {
            sourceInspection.value = inspection || null;
            sourceSelected.value = selected;
            sourceError.value = '';
            resetSourceCategoryMap(inspection);
            if (selected?.config) {
                sourceForm.review = !!selected.config.review || !!sourceDefaults.value.review_forced;
                sourceForm.scope_mode = selected.config.scope_mode || 'public';
                sourceForm.origin_target = selected.config.origin_target || '';
                sourceForm.character = selected.config.character || '';
                sourceForm.assign_character = !!sourceForm.character;
            }
        };

        const fetchStats = async () => {
            try {
                const res = await apiFetch('api/stats');
                const data = await res.json();
                Object.assign(stats, data.stats || {});
            } catch (e) {
                console.error(e);
            }
        };

        const healthStatus = ref('unknown');
        const checkHealth = async () => {
            const start = performance.now();
            try {
                const res = await apiFetch('api/health');
                const data = await res.json();
                setupInfo.value = data.setup || null;
                healthStatus.value = (performance.now() - start) < 200 ? 'ok' : 'slow';
            } catch (e) { healthStatus.value = 'error'; }
        };

        let imageRequestId = 0;
        const fetchImages = async (page = 1) => {
            const requestId = ++imageRequestId;
            loading.value = true;
            try {
                const params = new URLSearchParams({
                    page: page.toString(),
                    size: pageSize.value.toString(),
                    q: searchQuery.value,
                    category: selectedCategory.value === '__favorite__' ? '' : selectedCategory.value,
                    sort: sortBy.value,
                    library: selectedLibrary.value,
                });
                if (selectedCategory.value === '__favorite__') {
                    params.set('favorite_only', 'true');
                }
                if (selectedCharacter.value) {
                    params.set('character', selectedCharacter.value);
                }
                const res = await apiFetch('api/images?' + params.toString());
                const data = await res.json();
                if (requestId !== imageRequestId) return;
                const nextImages = data.images || [];
                const nextTotal = Number(data.total || 0);
                const lastPage = Math.max(1, Math.ceil(nextTotal / pageSize.value));

                if (page > lastPage && nextTotal > 0) {
                    return await fetchImages(lastPage);
                }

                currentPage.value = page;
                images.value = nextImages;
                total.value = nextTotal;
                libraryCategoryTotal.value = Number(data.category_total ?? nextTotal);
                categories.value = normalizeCategories(data.categories);
                characters.value = Array.isArray(data.characters) ? data.characters : [];
                unassignedCharacterCount.value = Number(data.unassigned_character_count || 0);
                favoriteCount.value = Number(data.favorite_count || 0);
                Object.assign(libraries, data.libraries || {});
                automaticLimit.value = Number(data.automatic_limit || 100);
                const currentHashes = new Set(nextImages.map(img => img.hash));
                for (const hash of Object.keys(imageDataUrls)) {
                    if (!currentHashes.has(hash)) delete imageDataUrls[hash];
                }
                for (const hash of Object.keys(originalDataUrls)) {
                    if (!currentHashes.has(hash)) delete originalDataUrls[hash];
                }
                nextTick(() => observeImages());
                if (isBiliTheme.value) {
                    // B 站风信息流一次只展示一页，直接预热缩略图，避免骨架/空白封面。
                    nextImages.forEach((img) => { if (img.hash) loadImageData(img.hash); });
                }
                if (selectedImages.value.size > 0) {
                    const visibleHashes = new Set(nextImages.map((img) => img.hash));
                    selectedImages.value = new Set(
                        Array.from(selectedImages.value).filter((hash) => visibleHashes.has(hash))
                    );
                }
                return nextImages;
            } catch (e) {
                console.error(e);
                return [];
            } finally {
                if (requestId === imageRequestId) loading.value = false;
            }
        };

        const fetchEmotions = async () => {
            try {
                const res = await apiFetch('api/emotions');
                const data = await res.json();
                availableEmotions.value = data.emotions || [];
            } catch (e) {
                console.error(e);
            }
        };

        const fetchPendingStats = async () => {
            try {
                const res = await apiFetch('api/pending/stats');
                const data = await res.json();
                if (data.success) Object.assign(pendingStats, data.stats);
            } catch (e) { console.error(e); }
        };

        const fetchPendingImages = async (page = 1, silent = false) => {
            if (pendingFetchLock) return;
            pendingFetchLock = true;
            if (!silent) pendingLoading.value = true;
            try {
                const params = new URLSearchParams({
                    page: page.toString(),
                    size: pendingPageSize.value.toString(),
                    q: pendingSearchQuery.value,
                    category: pendingCategory.value,
                });
                const res = await apiFetch('api/pending?' + params.toString());
                const data = await res.json();
                if (!data.success) {
                    pendingImages.value = [];
                    pendingTotal.value = 0;
                    pendingCategoryTotal.value = 0;
                    return;
                }
                const nextImages = data.images || [];
                const nextTotal = Number(data.total || 0);
                const nextCategories = normalizeCategories(data.categories);
                const nextCategoryTotal = Number(data.category_total);
                const lastPage = Math.max(1, Math.ceil(nextTotal / pendingPageSize.value));
                if (page > lastPage && nextTotal > 0) {
                    pendingFetchLock = false;
                    return await fetchPendingImages(lastPage);
                }
                pendingCurrentPage.value = page;
                pendingImages.value = nextImages;
                pendingTotal.value = nextTotal;
                pendingCategories.value = nextCategories.filter(category => category.count > 0);
                pendingCategoryTotal.value = Number.isFinite(nextCategoryTotal)
                    ? nextCategoryTotal
                    : nextCategories.reduce((sum, category) => sum + category.count, 0);
                nextImages.forEach(img => { if (img.hash) loadImageData(img.hash); });
            } catch (e) { console.error(e); }
            finally { pendingLoading.value = false; pendingFetchLock = false; }
        };

        const switchSection = (section) => {
            activeSection.value = section;
            sidebarOpen.value = false;
            if (section === 'pending') {
                if (foTab.value === 'inv') foTab.value = 'data';
                fetchPendingStats();
                fetchPendingImages(1);
            } else {
                if (foTab.value === 'data') foTab.value = 'inv';
                fetchImages(1);
            }
        };

        const switchFoTab = (tab) => {
            foTab.value = tab;
            if (tab === 'inv' && activeSection.value !== 'library') {
                switchSection('library');
            } else if (tab === 'data' && activeSection.value !== 'pending') {
                switchSection('pending');
            } else {
                nextTick(observeImages);
            }
        };

        const jumpFoCategory = (categoryKey) => {
            foTab.value = 'inv';
            activeSection.value = 'library';
            selectLibraryCategory(categoryKey);
        };

        const libraryTitle = (library) => t('pages.dashboard.libraries.' + (library || 'all'), library === 'qq' ? 'QQ 表情包' : library || '全部表情');
        const retentionLabel = (img) => {
            if (img.source === 'qq_fav') return libraryTitle('qq');
            const key = img.is_favorite ? 'favorite' : img.character ? 'character' : ['external', 'pinned'].includes(img.retention_class) ? 'protected' : 'automatic';
            return t('pages.dashboard.layout.' + key, key);
        };
        const selectLibrary = (library) => {
            sidebarOpen.value = false;
            selectedLibrary.value = library;
            selectedCharacter.value = '';
            selectedCategory.value = '';
            selectedImages.value = new Set();
            fetchImages(1);
        };

        const selectLibraryCategory = (category) => {
            selectedCategory.value = category;
            sidebarOpen.value = false;
            fetchImages(1);
        };

        const selectLibraryCharacter = (character) => {
            selectedCharacter.value = character;
            selectedLibrary.value = character === '__none__' ? 'general' : character ? 'characters' : '';
            if (selectedCategory.value === '__favorite__') selectedCategory.value = '';
            sidebarOpen.value = false;
            fetchImages(1);
        };

        const selectPendingCategory = (category) => {
            pendingCategory.value = category;
            sidebarOpen.value = false;
            fetchPendingImages(1);
        };

        const hasActiveLibraryFilters = computed(() => (
            Boolean(selectedCategory.value || selectedCharacter.value || String(searchQuery.value || '').trim())
        ));
        const clearLibrarySearch = () => {
            if (!searchQuery.value) return;
            searchQuery.value = '';
            fetchImages(1);
        };
        const clearPendingSearch = () => {
            if (!pendingSearchQuery.value) return;
            pendingSearchQuery.value = '';
            fetchPendingImages(1);
        };
        const clearLibraryFilters = () => {
            selectedCategory.value = '';
            selectedCharacter.value = '';
            if (selectedLibrary.value === 'characters') selectedLibrary.value = '';
            searchQuery.value = '';
            fetchImages(1);
        };

        const pendingDebouncedSearch = () => {
            clearTimeout(searchTimeout);
            searchTimeout = setTimeout(() => fetchPendingImages(1), 400);
        };

        const approvePending = async (id) => {
            if (pendingApproving.value.has(id)) return;
            pendingApproving.value = new Set([...pendingApproving.value, id]);
            try {
                const res = await apiFetch('api/pending/approve', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ id }),
                });
                const data = await res.json();
                if (data.success) {
                    showAlert(t('pages.dashboard.alerts.pending_approved', 'Approved {count} item(s).').replace('{count}', data.approved) + pendingQueuedMessage(data), 'success');
                    await fetchPendingImages(pendingCurrentPage.value);
                    await fetchPendingStats();
                } else {
                    showAlert(`${t('pages.dashboard.alerts.approve_failed', 'Approve failed')}: ${data.error || t('pages.dashboard.messages.unknown_error', 'Unknown error')}`, 'error');
                }
            } catch (e) { showAlert(`${t('pages.dashboard.alerts.approve_failed', 'Approve failed')}: ${e.message}`, 'error'); }
            finally { const ids = new Set(pendingApproving.value); ids.delete(id); pendingApproving.value = ids; }
        };

        // 审核区元数据编辑
        const openPendingEdit = async (item) => {
            if (!item || item.id == null) return;
            pendingEditId.value = item.id;
            pendingEditForm.hash = item.hash || '';
            pendingEditForm.category = item.category || '';
            pendingEditForm.scope_mode = item.scope_mode || 'public';
            pendingEditForm.desc = item.desc || '';
            pendingEditForm.tagsText = (item.tags || []).join(', ');
            pendingEditForm.scenesText = (item.scenes || []).join(', ');
            pendingEditForm.overlay_text = item.overlay_text || '';
            pendingEditForm.character = item.character || '';
            pendingEditOpen.value = true;
            if (item.hash && !imageDataUrls[item.hash]) {
                loadImageData(item.hash);
            }
        };

        const closePendingEdit = () => {
            pendingEditOpen.value = false;
            pendingEditId.value = null;
        };

        const savePendingEdit = async (alsoApprove) => {
            if (!pendingEditId.value) return;
            try {
                const payload = {
                    id: pendingEditId.value,
                    category: pendingEditForm.category,
                    scope_mode: pendingEditForm.scope_mode,
                    desc: pendingEditForm.desc,
                    tags: parseListField(pendingEditForm.tagsText),
                    scenes: parseListField(pendingEditForm.scenesText),
                    overlay_text: pendingEditForm.overlay_text || '',
                    character: pendingEditForm.character || '',
                };
                const res = await apiFetch('api/pending/update', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(payload),
                });
                const data = await res.json();
                if (!data.success) {
                    showAlert(`${t('pages.dashboard.alerts.save_failed', 'Save failed')}: ${data.error || t('pages.dashboard.messages.unknown_error', 'Unknown error')}`, 'error');
                    return;
                }

                if (alsoApprove) {
                    await approvePending(pendingEditId.value);
                    closePendingEdit();
                    return;
                }

                // 仅保存：刷新当前页
                showAlert(t('pages.dashboard.alerts.pending_saved', 'Pending item saved.'), 'success');
                closePendingEdit();
                await fetchPendingImages(pendingCurrentPage.value);
                await fetchPendingStats();
            } catch (e) {
                showAlert(`${t('pages.dashboard.alerts.save_failed', 'Save failed')}: ${e.message}`, 'error');
            }
        };

        const rejectPending = async (id, blacklist = false) => {
            try {
                const res = await apiFetch('api/pending/reject', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ id, blacklist }),
                });
                const data = await res.json();
                if (data.success) {
                    const suffix = data.blacklisted ? ` ${t('pages.dashboard.alerts.and_blacklisted', '(blacklisted)')}` : '';
                    showAlert(t('pages.dashboard.alerts.pending_deleted', 'Deleted {count} item(s).').replace('{count}', data.deleted) + suffix, 'success');
                    await fetchPendingImages(pendingCurrentPage.value);
                    await fetchPendingStats();
                } else {
                    showAlert(`${t('pages.dashboard.alerts.delete_failed', 'Delete failed')}: ${data.error || t('pages.dashboard.messages.unknown_error', 'Unknown error')}`, 'error');
                }
            } catch (e) { showAlert(`${t('pages.dashboard.alerts.delete_failed', 'Delete failed')}: ${e.message}`, 'error'); }
        };

        const approvePendingBatch = async () => {
            const ids = Array.from(pendingSelectedImages.value);
            if (!ids.length) { showAlert(t('pages.dashboard.alerts.select_pending_first', 'Select pending items first.')); return; }
            const confirmed = await showConfirm(
                t('pages.dashboard.confirm.pending_approve_batch', 'Approve {count} pending item(s)?').replace('{count}', ids.length)
            );
            if (!confirmed) return;
            try {
                const res = await apiFetch('api/pending/approve', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ ids }),
                });
                const data = await res.json();
                if (data.approved) {
                    const failed = data.errors?.length
                        ? ` ${t('pages.dashboard.alerts.failed_count', '{count} failed.').replace('{count}', data.errors.length)}`
                        : '';
                    showAlert(t('pages.dashboard.alerts.pending_approved', 'Approved {count} item(s).').replace('{count}', data.approved) + pendingQueuedMessage(data) + failed);
                }
                pendingSelectedImages.value = new Set();
                pendingBatchMode.value = false;
                await fetchPendingImages(pendingCurrentPage.value);
                await fetchPendingStats();
            } catch (e) { showAlert(`${t('pages.dashboard.alerts.batch_approve_failed', 'Batch approve failed')}: ${e.message}`, 'error'); }
        };

        const rejectPendingBatch = async (blacklist = false) => {
            const ids = Array.from(pendingSelectedImages.value);
            if (!ids.length) { showAlert(t('pages.dashboard.alerts.select_pending_first', 'Select pending items first.')); return; }
            const key = blacklist
                ? 'pages.dashboard.confirm.pending_delete_blacklist_batch'
                : 'pages.dashboard.confirm.pending_delete_batch';
            const fallback = blacklist
                ? 'Delete and blacklist {count} pending item(s)?'
                : 'Delete {count} pending item(s)?';
            const confirmed = await showConfirm(t(key, fallback).replace('{count}', ids.length));
            if (!confirmed) return;
            try {
                const res = await apiFetch('api/pending/reject', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ ids, blacklist }),
                });
                const data = await res.json();
                if (data.success) {
                    const suffix = data.blacklisted
                        ? ` ${t('pages.dashboard.alerts.blacklisted_count', 'Blacklisted {count} item(s).').replace('{count}', data.blacklisted)}`
                        : '';
                    showAlert(t('pages.dashboard.alerts.pending_deleted', 'Deleted {count} item(s).').replace('{count}', data.deleted) + suffix, 'success');
                }
                pendingSelectedImages.value = new Set();
                pendingBatchMode.value = false;
                await fetchPendingImages(pendingCurrentPage.value);
                await fetchPendingStats();
            } catch (e) { showAlert(`${t('pages.dashboard.alerts.batch_delete_failed', 'Batch delete failed')}: ${e.message}`, 'error'); }
        };

        const pendingBatchMode = ref(false);
        const pendingSelectedImages = ref(new Set());

        const togglePendingBatchMode = () => {
            pendingBatchMode.value = !pendingBatchMode.value;
            if (!pendingBatchMode.value) pendingSelectedImages.value = new Set();
        };

        const togglePendingSelection = (item) => {
            const s = new Set(pendingSelectedImages.value);
            s.has(item.id) ? s.delete(item.id) : s.add(item.id);
            pendingSelectedImages.value = s;
        };

        const allPendingSelected = Vue.computed(() => {
            const imgs = pendingImages.value;
            if (!imgs.length) return false;
            const selected = pendingSelectedImages.value;
            return imgs.every(img => selected.has(img.id));
        });

        const toggleSelectAllPending = () => {
            const currentIds = new Set(pendingImages.value.map(img => img.id));
            if (allPendingSelected.value) {
                pendingSelectedImages.value = new Set();
            } else {
                pendingSelectedImages.value = currentIds;
            }
        };

        const loadAll = async () => {
            await fetchStats();
            await fetchEmotions();
            await fetchImages(1);
        };

        const debouncedSearch = () => {
            clearTimeout(searchTimeout);
            searchTimeout = setTimeout(() => fetchImages(1), 400);
        };

        const refreshView = async () => {
            await fetchImages(currentPage.value);
            await fetchStats();
        };

        const buildMissingReanalysisScope = () => {
            const lib = selectedLibrary.value || '';
            const rawCat = selectedCategory.value || '';
            const isFavCat = rawCat === '__favorite__';
            const cat = isFavCat ? '' : rawCat;
            const charKey = selectedCharacter.value || '';
            const params = {};
            if (lib) params.library = lib;
            if (cat) params.category = cat;
            if (charKey) params.character = charKey;
            if (isFavCat) params.favorite_only = 'true';

            const labels = [];
            if (lib) labels.push(libraryTitle(lib));
            if (charKey) {
                const cl = charKey === '__none__'
                    ? t('pages.dashboard.characters.unassigned', '通用表情库')
                    : characterLabel(charKey);
                if (!labels.includes(cl)) labels.push(cl);
            }
            if (isFavCat) {
                const fl = libraryTitle('favorites');
                if (!labels.includes(fl)) labels.push(fl);
            } else if (cat) {
                labels.push(getCategoryName(cat));
            }
            return { params, label: labels.join(' · ') };
        };

        const reanalysis = createBatchReanalysis({
            ref, computed, apiFetch, selectedImages, showConfirm, showAlert, refreshView, t,
            loadThumbnail: (hash) => imagePreviewClient.loadThumbnail(hash),
            getMissingScope: buildMissingReanalysisScope,
        });
        const {
            job: reanalysisJob, open: reanalysisOpen, error: reanalysisError,
            submitting: reanalysisSubmitting, busy: reanalysisBusy,
            startSelected: startBatchReanalysis, startMissing: startMissingReanalysis,
            retryFailed: retryBatchReanalysis,
            cancel: cancelBatchReanalysis,
            readyResults: reanalysisReady, reviewHash: reanalysisHash,
            reviewResult: reanalysisResult, reviewImage: reanalysisImage,
            reviewLoading: reanalysisLoading, selectResult: selectReanalysisResult,
            saveResult: saveReanalysisResult, discardResult: discardReanalysisResult,
            saveAllResults: saveAllReanalysisResults, discardAllResults: discardAllReanalysisResults,
        } = reanalysis;

        const sourceActions = createSourceActions({
            apiFetch,
            applySourceInspection,
            resetSourceCategoryMap,
            fetchSources,
            refreshView,
            showConfirm,
            t,
            sourceLoading,
            sourceError,
            sourceFile,
            sourceUploadedPath,
            sourceSelected,
            sourceInspection,
            sourceCategoryMap,
            sourceForm,
            sourceDefaults,
            sourceJob,
        });
        const {
            handleSourceFile,
            inspectExternalApi,
            inspectGitHubSource,
            inspectSource,
            startSourceImport,
            syncSource,
            cancelSourceJob,
            forgetSource,
        } = sourceActions;

        const prevPage = () => currentPage.value > 1 && fetchImages(currentPage.value - 1);
        const nextPage = () => currentPage.value * pageSize.value < total.value && fetchImages(currentPage.value + 1);

        const openPreview = (img) => {
            previewSource.value = 'library';
            previewItem.value = img;
            previewOpen.value = true;
            vlmReanalysisError.value = '';
            vlmReanalysisResult.value = null;
            resetPreviewZoom();
            requestOriginalForPreview(img?.hash);
        };

        const closeContextMenu = () => {
            contextMenu.open = false;
            contextMenu.img = null;
        };
        const openContextMenu = (event, img) => {
            if (!img) return;
            event?.preventDefault?.();
            event?.stopPropagation?.();
            const rect = event?.currentTarget?.getBoundingClientRect?.();
            const rawX = Number(event?.clientX) || (rect ? rect.right - 8 : 12);
            const rawY = Number(event?.clientY) || (rect ? rect.top + 8 : 12);
            const menuWidth = 224;
            const menuHeight = 320;
            contextMenu.x = Math.max(8, Math.min(rawX, window.innerWidth - menuWidth - 8));
            contextMenu.y = Math.max(8, Math.min(rawY, window.innerHeight - menuHeight - 8));
            contextMenu.img = img;
            contextMenu.open = true;
        };

        const openPendingPreview = (item) => {
            if (!item) return;
            previewSource.value = 'pending';
            previewItem.value = item;
            previewOpen.value = true;
            resetPreviewZoom();
            requestOriginalForPreview(item.hash);
        };

        const closePreview = () => {
            if (savingEdit.value) return;
            previewOpen.value = false;
            previewItem.value = null;
            previewSource.value = 'library';
            isEditing.value = false;
            vlmReanalysisError.value = '';
            vlmReanalysisResult.value = null;
            previewLoading.value = false;
            resetPreviewZoom();
            pruneOriginalUrls();
        };

        // 审核动作前先取好下一张：approve/reject 会刷新列表，动作后再找就找不到了
        const nextPendingAfter = (id) => {
            const list = pendingImages.value;
            const idx = list.findIndex((i) => i.id === id);
            return list[idx + 1] || list[idx - 1] || null;
        };

        const settlePendingPreview = (actedId) => {
            const next = nextPendingAfter(actedId);
            if (next) {
                previewItem.value = next;
                resetPreviewZoom();
                requestOriginalForPreview(next.hash);
            } else {
                closePreview();
            }
        };

        const approvePreviewPending = async () => {
            const id = previewItem.value?.id;
            if (id == null) return;
            settlePendingPreview(id);
            await approvePending(id);
        };

        const rejectPreviewPending = async (blacklist = false) => {
            const id = previewItem.value?.id;
            if (id == null) return;
            settlePendingPreview(id);
            await rejectPending(id, blacklist);
        };

        const editPreviewPending = () => {
            const item = previewItem.value;
            if (!item || item.id == null) return;
            closePreview();
            openPendingEdit(item);
        };

        const previewListLength = computed(() => (
            previewSource.value === 'pending' ? pendingImages.value.length : images.value.length
        ));

        const navigateImage = (direction) => {
            if (!previewItem.value) return;
            const isPending = previewSource.value === 'pending';
            const list = isPending ? pendingImages.value : images.value;
            const idx = list.findIndex((i) => (
                isPending ? i.id === previewItem.value.id : i.hash === previewItem.value.hash
            ));
            const nextIdx = idx + direction;
            if (nextIdx >= 0 && nextIdx < list.length) {
                previewItem.value = list[nextIdx];
                vlmReanalysisError.value = '';
                vlmReanalysisResult.value = null;
                resetPreviewZoom();
                requestOriginalForPreview(previewItem.value.hash);
            }
        };
        const prevImage = () => navigateImage(-1);
        const nextImage = () => navigateImage(1);

        const normalizeVlmResult = (data) => ({
            category: String(data?.category || ''),
            tags: parseListField(data?.tags),
            description: String(data?.description || data?.desc || ''),
            overlay_text: String(data?.overlay_text || ''),
            scenes: parseSceneList(Array.isArray(data?.scenes) ? data.scenes.join(', ') : data?.scenes),
            emotions: emotionKeys(data),
        });

        const formatAnalysisValue = (value) => {
            if (Array.isArray(value)) {
                return value.length ? value.join('、') : t('pages.dashboard.messages.none', '无');
            }
            const text = String(value || '').trim();
            return text || t('pages.dashboard.messages.none', '无');
        };

        const reanalyzePreview = async () => {
            const item = previewItem.value;
            if (!item?.hash || vlmReanalysisLoading.value) return;
            const hash = item.hash;
            vlmReanalysisLoading.value = true;
            vlmReanalysisError.value = '';
            vlmReanalysisResult.value = null;
            try {
                const res = await apiFetch('api/analyze', {
                    method: 'POST',
                    body: JSON.stringify({ hash }),
                });
                const data = await res.json();
                if (!data?.success) {
                    throw new Error(data?.error || t('pages.dashboard.alerts.reanalyze_failed', 'Re-analysis failed.'));
                }
                if (previewItem.value?.hash === hash) {
                    vlmReanalysisResult.value = {
                        hash,
                        before: normalizeVlmResult(item),
                        after: normalizeVlmResult(data),
                    };
                }
            } catch (e) {
                if (previewItem.value?.hash === hash) {
                    vlmReanalysisError.value = e.message || t('pages.dashboard.alerts.reanalyze_failed', 'Re-analysis failed.');
                }
            } finally {
                vlmReanalysisLoading.value = false;
            }
        };

        const applyReanalysis = async () => {
            const comparison = vlmReanalysisResult.value;
            const item = previewItem.value;
            if (!comparison || !item?.hash || comparison.hash !== item.hash || vlmReanalysisApplying.value) return;
            vlmReanalysisApplying.value = true;
            vlmReanalysisError.value = '';
            try {
                const after = comparison.after;
                const res = await apiFetch('api/images/update', {
                    method: 'POST',
                    body: JSON.stringify({
                        hash: item.hash,
                        category: after.category,
                        tags: after.tags,
                        desc: after.description,
                        scenes: after.scenes,
                        overlay_text: after.overlay_text,
                        emotions: after.emotions,
                    }),
                });
                const data = await res.json();
                if (!data?.success) throw new Error(data?.error || t('pages.dashboard.alerts.reanalyze_apply_failed', 'Failed to apply VLM result.'));
                const refreshedImages = await fetchImages(currentPage.value);
                const refreshedItem = refreshedImages.find((entry) => entry.hash === item.hash);
                if (refreshedItem) {
                    previewItem.value = refreshedItem;
                } else {
                    previewItem.value = {
                        ...item,
                        category: after.category,
                        tags: [...after.tags],
                        desc: after.description,
                        scenes: [...after.scenes],
                        overlay_text: after.overlay_text,
                        emotions: [...after.emotions],
                    };
                }
                vlmReanalysisResult.value = null;
                showAlert(t('pages.dashboard.alerts.reanalyze_applied', 'VLM result applied.'), 'success');
                await fetchStats();
            } catch (e) {
                vlmReanalysisError.value = e.message || t('pages.dashboard.alerts.reanalyze_apply_failed', 'Failed to apply VLM result.');
            } finally {
                vlmReanalysisApplying.value = false;
            }
        };

        const isTypingTarget = (e) => {
            const target = e.target;
            return Boolean(target && (target.matches?.('input, textarea, select') || target.isContentEditable));
        };
        const anyModalOpen = () => (
            confirmOpen.value || promptOpen.value || uploadOpen.value || batchUploadOpen.value
            || emotionsOpen.value || batchMoveOpen.value || batchScopeOpen.value || pendingEditOpen.value
            || batchCharacterOpen.value || charactersOpen.value || reanalysisOpen.value
        );

        const handleKeydown = (e) => {
            if (isTypingTarget(e)) return;
            if (e.key === 'Escape') {
                if (contextMenu.open) { closeContextMenu(); return; }
                // 只关最上层弹窗，按堆叠顺序判断，避免一次 Esc 关掉好几层
                if (confirmOpen.value) { onConfirmNo(); return; }
                if (promptOpen.value) { onPromptCancel(); return; }
                if (pendingEditOpen.value) { closePendingEdit(); return; }
                if (uploadOpen.value) { closeUploadModal(); return; }
                if (batchUploadOpen.value) { closeBatchUploadModal(); return; }
                if (sourceOpen.value) { closeSourceModal(); return; }
                if (emotionsOpen.value) { closeEmotionsModal(); return; }
                if (charactersOpen.value) { closeCharactersModal(); return; }
                if (batchMoveOpen.value) { closeBatchMoveModal(); return; }
                if (batchCharacterOpen.value) { closeBatchCharacterModal(); return; }
                if (batchScopeOpen.value) { closeBatchScopeModal(); return; }
            }
            if (previewOpen.value) {
                if (anyModalOpen()) return;
                if (isEditing.value) return;
                if (e.key === 'ArrowLeft') prevImage();
                else if (e.key === 'ArrowRight') nextImage();
                else if (e.key === 'Escape') closePreview();
                else if (e.key === '+' || e.key === '=') previewZoom.value = clampZoom(previewZoom.value * 1.25);
                else if (e.key === '-' || e.key === '_') previewZoom.value = clampZoom(previewZoom.value / 1.25);
                else if (e.key === '0') resetPreviewZoom();
                return;
            }
            if (anyModalOpen()) return;
            if (activeSection.value !== 'pending' || !pendingImages.value.length) return;
            switch (e.key) {
                case 'ArrowRight':
                case 'ArrowDown': e.preventDefault(); movePendingFocus(1); break;
                case 'ArrowLeft':
                case 'ArrowUp': e.preventDefault(); movePendingFocus(-1); break;
                case 'Escape': focusedPendingId.value = null; break;
                case 'Enter': {
                    const item = pendingImages.value.find((i) => i.id === focusedPendingId.value);
                    if (item) openPendingPreview(item);
                    break;
                }
                case 'a':
                case 'A':
                    if (focusedPendingId.value != null) { approvePending(focusedPendingId.value); focusedPendingId.value = null; }
                    break;
                case 'r':
                case 'R':
                    if (focusedPendingId.value != null) { rejectPending(focusedPendingId.value, e.shiftKey); focusedPendingId.value = null; }
                    break;
                case 'b':
                case 'B':
                    if (focusedPendingId.value != null) { rejectPending(focusedPendingId.value, true); focusedPendingId.value = null; }
                    break;
                case 'e':
                case 'E': {
                    const item = pendingImages.value.find((i) => i.id === focusedPendingId.value);
                    if (item) openPendingEdit(item);
                    break;
                }
                default: break;
            }
        };

        const addEditEmotion = () => {
            const key = newEditEmotion.value;
            if (key && key !== editForm.category && !editForm.emotions.includes(key)) editForm.emotions.push(key);
            newEditEmotion.value = '';
        };
        const removeEditEmotion = (key) => {
            editForm.emotions = editForm.emotions.filter((item) => item !== key);
        };
        const addEditLabel = (field) => {
            const isScene = field === 'scene';
            const input = isScene ? newEditScene : newEditTag;
            const values = isScene ? parseSceneList(editForm.scene) : parseListField(editForm.tags);
            const additions = isScene ? parseSceneList(input.value) : parseListField(input.value);
            editForm[field] = [...new Set([...values, ...additions])].join(', ');
            input.value = '';
        };
        const removeEditLabel = (field, value) => {
            const values = field === 'scene' ? parseSceneList(editForm.scene) : parseListField(editForm.tags);
            editForm[field] = values.filter((item) => item !== value).join(', ');
        };
        const startEdit = (field = '') => {
            if (!previewItem.value || previewSource.value === 'pending') return;
            newEditEmotion.value = '';
            newEditTag.value = '';
            newEditScene.value = '';
            Object.assign(editForm, {
                category: previewItem.value.category,
                emotions: emotionKeys(previewItem.value).filter((key) => key !== previewItem.value.category),
                tags: (previewItem.value.tags || []).join(', '),
                scene: (previewItem.value.scenes || []).join('、'),
                desc: previewItem.value.desc,
                overlay_text: previewItem.value.overlay_text || '',
                character: previewItem.value.character || '',
                scope_mode: previewItem.value.scope_mode || 'public',
            });
            isEditing.value = true;
            if (typeof field === 'string' && field) {
                nextTick(() => document.querySelector(`[data-edit-field="${field}"]`)?.focus());
            }
        };

        const cancelEdit = () => {
            if (savingEdit.value) return;
            isEditing.value = false;
        };

        const saveEdit = async () => {
            if (!previewItem.value || savingEdit.value) return;
            savingEdit.value = true;
            if (newEditEmotion.value) addEditEmotion();
            if (newEditTag.value.trim()) addEditLabel('tags');
            if (newEditScene.value.trim()) addEditLabel('scene');
            try {
                const res = await apiFetch('api/images/update', {
                    method: 'POST',
                    body: JSON.stringify({ ...editForm, emotions: editedEmotionKeys(editForm), hash: previewItem.value.hash }),
                });
                const data = await res.json();
                if (data.success) {
                    isEditing.value = false;
                    const refreshedImages = await fetchImages(currentPage.value);
                    const refreshedItem = refreshedImages.find((item) => item.hash === previewItem.value.hash);
                    if (refreshedItem) {
                        previewItem.value = refreshedItem;
                    } else {
                        previewItem.value.category = editForm.category;
                        previewItem.value.emotions = editedEmotionKeys(editForm);
                        previewItem.value.tags = editForm.tags.split(',').map((t) => t.trim()).filter((t) => t);
                        previewItem.value.scenes = parseSceneList(editForm.scene);
                        previewItem.value.desc = editForm.desc;
                        previewItem.value.overlay_text = editForm.overlay_text || '';
                        previewItem.value.character = editForm.character || '';
                        previewItem.value.scope_mode = editForm.scope_mode || 'public';
                    }
                    await fetchStats();
                } else {
                    showAlert(data.error || t('pages.dashboard.alerts.save_failed', 'Save failed.'));
                }
            } catch (e) {
                showAlert(`${t('pages.dashboard.alerts.save_failed', 'Save failed')}: ${e.message}`, 'error');
            } finally {
                savingEdit.value = false;
            }
        };

        const deleteImage = async (img, blacklist = false) => {
            const msg = blacklist
                ? t(
                    'pages.dashboard.confirm.delete_and_blacklist_image',
                    'Delete and blacklist this image?\nIt will no longer be auto-collected.'
                )
                : t(
                    'pages.dashboard.confirm.delete_image',
                    'Delete this image? This action cannot be undone.'
                );
            if (!await showConfirm(msg)) return;
            try {
                const res = await apiFetch('api/images/delete', {
                    method: 'POST',
                    body: JSON.stringify({ hash: img.hash, blacklist }),
                });
                // apiFetch 只要不抛异常就恒为 ok:true，必须读 body 里的 success
                const data = await res.json().catch(() => ({}));
                if (res.ok && data.success) {
                    closePreview();
                    if (images.value.length === 1 && currentPage.value > 1) {
                        currentPage.value--;
                    }
                    refreshView();
                } else {
                    showAlert(data.error || t('pages.dashboard.alerts.delete_failed', 'Delete failed.'));
                }
            } catch (e) {
                showAlert(t('pages.dashboard.alerts.action_failed', 'Action failed.'));
            }
        };

        const toggleBatchMode = () => {
            isBatchMode.value = !isBatchMode.value;
            selectedImages.value = new Set();
        };

        const toggleSelection = (img) => {
            const next = new Set(selectedImages.value);
            if (next.has(img.hash)) {
                next.delete(img.hash);
            } else {
                next.add(img.hash);
            }
            selectedImages.value = next;
        };

        const selectAll = () => {
            selectedImages.value = selectedImages.value.size === images.value.length
                ? new Set()
                : new Set(images.value.map(i => i.hash));
        };

        const handleBatchDelete = async () => {
            if (selectedImages.value.size === 0) return;
            if (!await showConfirm(
                t('pages.dashboard.confirm.delete_selected_images', 'Delete {count} selected image(s)?')
                    .replace('{count}', selectedImages.value.size)
            )) return;

            try {
                const res = await apiFetch('api/images/batch-delete', {
                    method: 'POST',
                    body: JSON.stringify({ hashes: Array.from(selectedImages.value) }),
                });
                const data = await res.json();
                if (data.success) {
                    selectedImages.value = new Set();
                    refreshView();
                } else {
                    showAlert(data.error || t('pages.dashboard.alerts.delete_failed', 'Delete failed.'));
                }
            } catch (e) {
                showAlert(`${t('pages.dashboard.alerts.action_failed', 'Action failed')}: ${e.message}`);
            }
        };

        const openBatchMoveModal = () => {
            if (selectedImages.value.size === 0) return;
            batchTargetCategory.value = '';
            batchMoveOpen.value = true;
        };

        const closeBatchMoveModal = () => {
            batchMoveOpen.value = false;
        };

        const openBatchCharacterModal = () => {
            if (selectedImages.value.size === 0) return;
            batchTargetCharacter.value = '';
            batchCharacterOpen.value = true;
        };

        const closeBatchCharacterModal = () => {
            batchCharacterOpen.value = false;
        };

        const confirmBatchCharacter = async () => {
            try {
                const res = await apiFetch('api/images/batch-character', {
                    method: 'POST',
                    body: JSON.stringify({
                        hashes: Array.from(selectedImages.value),
                        character: batchTargetCharacter.value || '',
                    }),
                });
                const data = await res.json();
                if (data.success) {
                    batchCharacterOpen.value = false;
                    selectedImages.value = new Set();
                    isBatchMode.value = false;
                    refreshView();
                } else {
                    showAlert(data.error || t('pages.dashboard.alerts.save_failed', 'Save failed.'));
                }
            } catch (e) {
                showAlert(`${t('pages.dashboard.alerts.action_failed', 'Action failed')}: ${e.message}`);
            }
        };

        const openBatchScopeModal = () => {
            if (selectedImages.value.size === 0) return;
            batchScopeMode.value = 'public';
            batchScopeOpen.value = true;
        };

        const closeBatchScopeModal = () => {
            batchScopeOpen.value = false;
        };

        const confirmBatchMove = async () => {
            if (!batchTargetCategory.value) return;
            try {
                const res = await apiFetch('api/images/batch-move', {
                    method: 'POST',
                    body: JSON.stringify({
                        hashes: Array.from(selectedImages.value),
                        category: batchTargetCategory.value,
                    }),
                });
                const data = await res.json();
                if (data.success) {
                    batchMoveOpen.value = false;
                    selectedImages.value = new Set();
                    isBatchMode.value = false;
                    refreshView();
                } else {
                    showAlert(data.error || t('pages.dashboard.alerts.move_failed', 'Move failed.'));
                }
            } catch (e) {
                showAlert(`${t('pages.dashboard.alerts.action_failed', 'Action failed')}: ${e.message}`);
            }
        };

        const confirmBatchScope = async () => {
            if (!batchScopeMode.value) return;
            try {
                const res = await apiFetch('api/images/batch-scope', {
                    method: 'POST',
                    body: JSON.stringify({
                        hashes: Array.from(selectedImages.value),
                        scope_mode: batchScopeMode.value,
                    }),
                });
                const data = await res.json();
                if (data.success) {
                    batchScopeOpen.value = false;
                    selectedImages.value = new Set();
                    isBatchMode.value = false;
                    await fetchImages(currentPage.value);
                    if (Number(data.skipped || 0) > 0) {
                        showAlert(
                            t(
                                'pages.dashboard.alerts.batch_scope_partial',
                                'Updated {count} image(s). {skipped} skipped because origin group info is missing.'
                            )
                                .replace('{count}', data.count || 0)
                                .replace('{skipped}', data.skipped)
                        );
                    }
                } else {
                    showAlert(data.error || t('pages.dashboard.alerts.scope_set_failed', 'Scope update failed.'));
                }
            } catch (e) {
                showAlert(`${t('pages.dashboard.alerts.action_failed', 'Action failed')}: ${e.message}`);
            }
        };

        const toggleScope = async (img, scopeMode) => {
            if (!img) return;
            try {
                const res = await apiFetch('api/images/update', {
                    method: 'POST',
                    body: JSON.stringify({ hash: img.hash, scope_mode: scopeMode }),
                });
                const data = await res.json();
                if (data.success) {
                    if (previewItem.value && previewItem.value.hash === img.hash) {
                        previewItem.value.scope_mode = scopeMode;
                    }
                    await fetchImages(currentPage.value);
                } else if (data.error === 'Origin target missing') {
                    showAlert(t('pages.dashboard.alerts.scope_origin_missing', 'This image is missing origin group info and cannot be set to local.'));
                } else {
                    showAlert(data.error || t('pages.dashboard.alerts.scope_update_failed', 'Scope update failed.'));
                }
            } catch (e) {
                showAlert(`${t('pages.dashboard.alerts.action_failed', 'Action failed')}: ${e.message}`);
            }
        };

        const favoriteCount = ref(0);

        const toggleFavorite = async (img) => {
            if (!img?.hash) return;
            const newValue = !img.is_favorite;
            try {
                const res = await apiFetch('api/images/update', {
                    method: 'POST',
                    body: JSON.stringify({ hash: img.hash, is_favorite: newValue }),
                });
                const data = await res.json();
                if (data.success) {
                    img.is_favorite = newValue;
                    favoriteCount.value += newValue ? 1 : -1;
                    await fetchImages(currentPage.value);
                } else { showAlert(data.error || t('pages.dashboard.alerts.action_failed', 'Action failed.')); }
            } catch (e) { showAlert(`${t('pages.dashboard.alerts.favorite_failed', 'Favorite update failed')}: ${e.message}`, 'error'); }
        };

        const runContextAction = async (action) => {
            const img = contextMenu.img;
            if (!img) return;
            closeContextMenu();
            if (action === 'preview') openPreview(img);
            else if (action === 'edit') {
                openPreview(img);
                await nextTick();
                startEdit();
            } else if (action === 'favorite') await toggleFavorite(img);
            else if (action === 'select') {
                if (!isBatchMode.value) isBatchMode.value = true;
                toggleSelection(img);
            } else if (action === 'download') await downloadImage(img);
            else if (action === 'delete') await deleteImage(img, false);
            else if (action === 'blacklist') await deleteImage(img, true);
        };

        const batchSetFavorite = async (favorite) => {
            if (selectedImages.value.size === 0) return;
            try {
                const res = await apiFetch('api/images/batch-favorite', {
                    method: 'POST',
                    body: JSON.stringify({ hashes: Array.from(selectedImages.value), favorite }),
                });
                const data = await res.json();
                if (data.success) {
                    selectedImages.value = new Set();
                    isBatchMode.value = false;
                    await fetchImages(currentPage.value);
                    showAlert(
                        t(
                            favorite ? 'pages.dashboard.alerts.batch_favorite_added' : 'pages.dashboard.alerts.batch_favorite_removed',
                            favorite ? 'Favorited {count} image(s).' : 'Removed favorites from {count} image(s).'
                        ).replace('{count}', data.count || 0)
                    );
                } else { showAlert(data.error || t('pages.dashboard.alerts.batch_action_failed', 'Batch action failed.')); }
            } catch (e) { showAlert(`${t('pages.dashboard.alerts.batch_action_failed', 'Batch action failed')}: ${e.message}`, 'error'); }
        };

        const runStorageCleanup = async () => {
            try {
                const scanRes = await apiFetch('api/storage/scan');
                const scan = await scanRes.json();
                if (!scan.success) {
                    showAlert(scan.error || t('pages.dashboard.alerts.storage_scan_failed', 'Storage scan failed.'));
                    return;
                }
                const totalCount =
                    Number(scan.stale_index?.count || 0) +
                    Number(scan.orphan_files?.count || 0) +
                    Number(scan.thumb_cache?.count || 0) +
                    Number(scan.temp_files?.count || 0);
                if (totalCount <= 0) {
                    showAlert(t('pages.dashboard.alerts.storage_nothing_to_clean', 'No storage items need cleanup.'));
                    return;
                }
                const ok = await showConfirm(
                    t(
                        'pages.dashboard.confirm.storage_cleanup',
                        'Found {count} cleanable item(s). This will remove stale indexes, orphan files, thumbnail cache, and temp files. Continue?'
                    ).replace('{count}', totalCount)
                );
                if (!ok) return;
                const cleanRes = await apiFetch('api/storage/cleanup', {
                    method: 'POST',
                    body: JSON.stringify({ strategy: 'balanced' }),
                });
                const clean = await cleanRes.json();
                if (!clean.success) {
                    showAlert(clean.error || t('pages.dashboard.alerts.storage_cleanup_failed', 'Storage cleanup failed.'));
                    return;
                }
                const removed = clean.removed || {};
                const removedCount = Object.values(removed).reduce((sum, value) => sum + Number(value || 0), 0);
                await fetchImages(currentPage.value);
                await fetchStats();
                showAlert(t('pages.dashboard.alerts.storage_cleanup_done', 'Storage cleanup completed. Processed {count} item(s).').replace('{count}', removedCount), 'success');
            } catch (e) {
                showAlert(`${t('pages.dashboard.alerts.storage_cleanup_failed', 'Storage cleanup failed')}: ${e.message}`, 'error');
            }
        };

        const repairSelectedScope = async () => {
            if (selectedImages.value.size === 0) return;
            const originTarget = await showPrompt(
                t(
                    'pages.dashboard.prompt.origin_scope',
                    'Enter the origin scope, for example group:123456 or user:123456.'
                )
            );
            if (!originTarget || !originTarget.trim()) return;
            try {
                const res = await apiFetch('api/images/scope-repair', {
                    method: 'POST',
                    body: JSON.stringify({
                        hashes: Array.from(selectedImages.value),
                        origin_target: originTarget.trim(),
                        scope_mode: 'local',
                        only_missing: false,
                    }),
                });
                const data = await res.json();
                if (data.success) {
                    selectedImages.value = new Set();
                    isBatchMode.value = false;
                    await fetchImages(currentPage.value);
                    showAlert(t('pages.dashboard.alerts.scope_repaired', 'Repaired origin scope for {count} image(s).').replace('{count}', data.count || 0), 'success');
                } else {
                    showAlert(data.error || t('pages.dashboard.alerts.scope_repair_failed', 'Origin scope repair failed.'));
                }
            } catch (e) {
                showAlert(`${t('pages.dashboard.alerts.scope_repair_failed', 'Origin scope repair failed')}: ${e.message}`);
            }
        };

        const openUploadModal = () => {
            uploadOpen.value = true;
            uploadFile.value = null;
            uploadPreviewUrl.value = null;
            uploadError.value = null;
            Object.assign(uploadForm, {
                emotion: selectedCategory.value || '',
                tags: '',
                scene: '',
                desc: '',
                overlay_text: '',
                character: '',
            });
            analysisScenes.value = [];
            fetchEmotions();
        };

        const closeUploadModal = () => {
            if (uploadPreviewUrl.value) URL.revokeObjectURL(uploadPreviewUrl.value);
            uploadOpen.value = false;
            analysisScenes.value = [];
        };

        const openBatchUploadModal = () => {
            batchUploadOpen.value = true;
            batchFiles.value = [];
            batchPreviews.value = [];
            batchUploadError.value = null;
            batchDragActive.value = false;
            batchTaskId.value = null;
            batchTaskStatus.value = null;
            Object.assign(batchUploadForm, {
                emotion: selectedCategory.value || '',
                autoAnalyze: false,
                character: selectedCharacter.value && selectedCharacter.value !== '__none__' ? selectedCharacter.value : '',
            });
            fetchEmotions();
        };

        const closeBatchUploadModal = () => {
            batchUploadOpen.value = false;
            batchDragActive.value = false;
            if (batchPollInterval) {
                clearInterval(batchPollInterval);
                batchPollInterval = null;
            }
        };

        const resetBatchInput = (inputEl) => {
            if (inputEl) inputEl.value = '';
        };

        const normalizeImageFiles = (fileList) => Array.from(fileList || []).filter((file) =>
            file && String(file.type || '').startsWith('image/')
        );

        const setBatchFiles = (files) => {
            batchPreviews.value.forEach((url) => URL.revokeObjectURL(url));
            batchFiles.value = files;
            batchPreviews.value = files.map((file) => URL.createObjectURL(file));
        };

        const clearBatchFiles = () => {
            setBatchFiles([]);
            resetBatchInput(batchFileInput.value);
            resetBatchInput(batchFolderInput.value);
        };

        const batchFileInput = ref(null);
        const batchFolderInput = ref(null);
        const openNativeFilePicker = (inputEl) => {
            if (!inputEl) return;
            resetBatchInput(inputEl);
            if (typeof inputEl.showPicker === 'function') {
                try {
                    inputEl.showPicker();
                    return;
                } catch (e) {
                    console.warn('showPicker failed, falling back to click():', e);
                }
            }
            inputEl.click();
        };
        const triggerBatchFileInput = () => {
            const el = batchFolderMode.value ? batchFolderInput.value : batchFileInput.value;
            openNativeFilePicker(el);
        };

        const handleBatchFileSelect = (e) => {
            const files = normalizeImageFiles(e.target?.files);
            if (files.length === 0) return;
            batchUploadError.value = null;
            setBatchFiles(files);
            resetBatchInput(e.target);
        };

        const batchAreaContainsDragTarget = (event) => {
            const currentTarget = event.currentTarget;
            const relatedTarget = event.relatedTarget;
            return Boolean(currentTarget && relatedTarget && currentTarget.contains(relatedTarget));
        };

        const onBatchDragEnter = (event) => {
            event.preventDefault();
            batchDragActive.value = true;
        };

        const onBatchDragOver = (event) => {
            event.preventDefault();
            if (event.dataTransfer) {
                event.dataTransfer.dropEffect = 'copy';
            }
            batchDragActive.value = true;
        };

        const onBatchDragLeave = (event) => {
            if (batchAreaContainsDragTarget(event)) return;
            batchDragActive.value = false;
        };

        const onBatchDrop = (event) => {
            event.preventDefault();
            batchDragActive.value = false;
            const files = normalizeImageFiles(event.dataTransfer?.files);
            if (files.length === 0) {
                batchUploadError.value = t('pages.dashboard.alerts.no_images_dropped', 'No image files were dropped.');
                return;
            }
            batchUploadError.value = null;
            setBatchFiles(files);
        };

        const formatBatchSize = () => {
            const totalSize = batchFiles.value.reduce((sum, f) => sum + f.size, 0);
            if (totalSize < 1024) return totalSize + ' B';
            if (totalSize < 1024 * 1024) return (totalSize / 1024).toFixed(1) + ' KB';
            return (totalSize / (1024 * 1024)).toFixed(1) + ' MB';
        };

        const submitBatchUpload = async () => {
            if (batchFiles.value.length === 0) return;
            if (!batchUploadForm.emotion && !batchUploadForm.autoAnalyze) {
                batchUploadError.value = t('pages.dashboard.alerts.select_category_or_auto', 'Select a category or enable auto analyze.');
                return;
            }
            if (batchUploadForm.autoAnalyze && batchFiles.value.length > 20) {
                const warnMsg = t(
                    'pages.dashboard.reanalysis.token_warning',
                    '待分析图片过多（共 {count} 张），请注意 token 消耗，是否继续？',
                ).replace('{count}', batchFiles.value.length);
                if (!await showConfirm(warnMsg)) return;
            }
            batchUploading.value = true;
            batchUploadError.value = null;
            try {
                const formData = new FormData();
                for (const file of batchFiles.value) {
                    formData.append('files', file);
                }
                if (batchUploadForm.emotion) {
                    formData.append('category', batchUploadForm.emotion);
                }
                formData.append('auto_analyze', String(batchUploadForm.autoAnalyze));
                if (batchUploadForm.character) {
                    formData.append('character', batchUploadForm.character);
                }

                const res = await apiFetch('api/images/batch-upload', { method: 'POST', body: formData });
                const data = await res.json();
                if (data.success) {
                    batchTaskId.value = data.task_id;
                    batchTaskTotal.value = data.total;
                    batchTaskProcessed.value = 0;
                    batchTaskSuccess.value = 0;
                    batchTaskFailed.value = 0;
                    startBatchStatusPoll();
                } else {
                    batchUploadError.value = data.error || t('pages.dashboard.alerts.upload_failed', 'Upload failed.');
                }
            } catch (e) {
                batchUploadError.value = t('pages.dashboard.alerts.upload_error', 'Upload error.');
            } finally {
                batchUploading.value = false;
            }
        };

        const startBatchStatusPoll = () => {
            if (batchPollInterval) clearInterval(batchPollInterval);
            batchPollInterval = setInterval(async () => {
                if (!batchTaskId.value) return;
                try {
                    const res = await apiFetch('api/images/batch-upload-status?task_id=' + batchTaskId.value);
                    const data = await res.json();
                    if (data.success) {
                        batchTaskStatus.value = data.status;
                        batchTaskProcessed.value = data.processed;
                        batchTaskSuccess.value = Number(data.success_count || 0);
                        batchTaskFailed.value = Number(data.failed_count || 0);
                        if (data.status === 'completed' || data.status === 'failed') {
                            clearInterval(batchPollInterval);
                            batchPollInterval = null;
                            if (data.status === 'completed') {
                                fetchImages(1);
                                fetchStats();
                            } else {
                                batchUploadError.value = data.error || t('pages.dashboard.alerts.batch_import_failed', 'Batch import failed.');
                            }
                        }
                    }
                } catch (e) {
                    console.error('Batch status poll error:', e);
                }
            }, 1000);
        };

        const resetBatchUpload = () => {
            batchTaskId.value = null;
            batchTaskStatus.value = null;
            batchDragActive.value = false;
            clearBatchFiles();
            batchUploadError.value = null;
        };

        const handleFileSelect = (e) => {
            const file = e.target.files[0];
            if (file && file.type.startsWith('image/')) {
                if (uploadPreviewUrl.value) URL.revokeObjectURL(uploadPreviewUrl.value);
                uploadFile.value = file;
                uploadPreviewUrl.value = URL.createObjectURL(file);
                uploadError.value = null;
                uploadForm.scene = '';
                analysisScenes.value = [];
            }
        };

        const submitUpload = async () => {
            if (!uploadFile.value) return;
            uploading.value = true;
            try {
                const base64Data = await fileToBase64(uploadFile.value);
                const uploadRes = await apiFetch('api/images/upload', {
                    method: 'POST',
                    body: JSON.stringify({
                        base64: base64Data,
                        filename: uploadFile.value.name,
                        category: uploadForm.emotion,
                        tags: uploadForm.tags,
                        scene: uploadForm.scene,
                        desc: uploadForm.desc,
                        overlay_text: uploadForm.overlay_text || '',
                        character: uploadForm.character || '',
                    }),
                });
                const uploadData = await uploadRes.json();
                if (!uploadData.success || !uploadData.hash) {
                    uploadError.value = uploadData.error || t('pages.dashboard.alerts.upload_failed', 'Upload failed.');
                    return;
                }
                closeUploadModal();
                if (uploadData.duplicate) {
                    showAlert(t('pages.dashboard.alerts.duplicate_image', 'This sticker already exists; skipped the duplicate.'));
                } else if (uploadData.similar) {
                    showAlert(t('pages.dashboard.alerts.similar_image', 'A similar sticker exists; added as a new image.'), 'info');
                }
                fetchImages(1);
                fetchStats();
            } catch (e) {
                uploadError.value = t('pages.dashboard.alerts.upload_error', 'Upload error.');
            } finally {
                uploading.value = false;
            }
        };

        const useImageAnalyzer = () => {
            const isAnalyzing = ref(false);

            const analyze = async (file) => {
                if (!file) {
                    throw new Error(t('pages.dashboard.alerts.select_image_first', 'Select an image first.'));
                }

                isAnalyzing.value = true;
                console.log('[Analyzer] Start analyzing image:', file.name);

                try {
                    const base64Data = await fileToBase64(file);
                    const res = await apiFetch('api/analyze', {
                        method: 'POST',
                        body: JSON.stringify({ base64: base64Data }),
                    });
                    const data = await res.json();

                    if (!data.success) {
                        throw new Error(data.error || t('pages.dashboard.alerts.analyze_failed', 'Analyze failed.'));
                    }

                    console.log('[Analyzer] Analyze success:', data);
                    return data;
                } catch (e) {
                    console.error('[Analyzer] Analyze failed:', e);
                    throw e;
                } finally {
                    isAnalyzing.value = false;
                }
            };

            const applyToForm = (data, form, categories = []) => {
                const result = { filled: false, fields: [] };

                if (data.category) {
                    const exists = categories.some(e => e.key === data.category);
                    if (exists) {
                        form.emotion = data.category;
                        result.fields.push('category');
                    } else if (categories.length > 0) {
                        console.warn('[Analyzer] Category missing, using default:', data.category);
                        form.emotion = categories[0].key;
                        result.fields.push('category');
                    }
                }

                if (data.tags && data.tags.length > 0) {
                    const existingTags = form.tags ? form.tags.split(',').map(t => t.trim()).filter(t => t) : [];
                    const newTags = data.tags.filter(t => !existingTags.includes(t));
                    if (newTags.length > 0) {
                        form.tags = [...existingTags, ...newTags].join(', ');
                        result.fields.push('tags');
                    }
                }

                if (Array.isArray(data.scenes) && data.scenes.length > 0) {
                    form.scene = parseSceneList(data.scenes.join(', ')).join(', ');
                    result.fields.push('scenes');
                }

                if (data.description && !form.desc) {
                    form.desc = data.description;
                    result.fields.push('desc');
                }
                if (data.overlay_text && !form.overlay_text) {
                    form.overlay_text = data.overlay_text;
                    result.fields.push('overlay_text');
                }

                result.filled = result.fields.length > 0;
                console.log('[Analyzer] Form fill result:', result);
                return result;
            };

            return {
                isAnalyzing,
                analyze,
                applyToForm,
            };
        };

        const imageAnalyzer = useImageAnalyzer();
        const analyzing = imageAnalyzer.isAnalyzing;

        const analyzeImage = async () => {
            uploadError.value = null;

            try {
                const data = await imageAnalyzer.analyze(uploadFile.value);
                analysisScenes.value = Array.isArray(data.scenes) ? data.scenes : [];
                const result = imageAnalyzer.applyToForm(data, uploadForm, availableEmotions.value);

                if (!result.filled) {
                    uploadError.value = t('pages.dashboard.alerts.no_valid_info', 'No valid information recognized.');
                }
            } catch (e) {
                uploadError.value = e.message || t('pages.dashboard.alerts.analyze_failed', 'Analyze failed.');
            }
        };

        const editingEmotionKey = ref('');
        const categoryCountFor = (key) => {
            const found = categories.value.find((item) => item.key === key);
            return found ? Number(found.count || 0) : 0;
        };
        const startEditEmotion = (cat) => {
            if (!cat?.key) return;
            editingEmotionKey.value = cat.key;
            newEmotion.key = cat.key;
            newEmotion.name = cat.name || '';
            newEmotion.desc = cat.desc || '';
        };
        const cancelEditEmotion = () => {
            editingEmotionKey.value = '';
            newEmotion.key = '';
            newEmotion.name = '';
            newEmotion.desc = '';
        };

        const openEmotionsModal = () => {
            editingEmotionKey.value = '';
            emotionsOpen.value = true;
            fetchEmotions();
        };

        const closeEmotionsModal = () => {
            editingEmotionKey.value = '';
            emotionsOpen.value = false;
        };

        const addEmotion = async () => {
            const key = String(newEmotion.key || '').trim().toLowerCase();
            if (!key) return;
            if (!/^[a-z][a-z0-9_-]{0,47}$/.test(key)) {
                showAlert(t('pages.dashboard.alerts.invalid_category_key', '分类 key 需以英文字母开头，仅含小写字母、数字、_、-，最长48字符。'));
                return;
            }
            if (/^(con|prn|aux|nul|other|unknown|com[1-9]|lpt[1-9])$/.test(key)) {
                showAlert(t('pages.dashboard.alerts.reserved_category_key', '该分类 key 是系统保留名称，请更换。'));
                return;
            }
            const displayName = String(newEmotion.name || '').trim();
            const duplicateName = displayName && availableEmotions.value.some(
                (item) => item.key !== key && String(item.name || '').trim().toLocaleLowerCase() === displayName.toLocaleLowerCase()
            );
            if (duplicateName) {
                showAlert(t('pages.dashboard.alerts.duplicate_category_name', '分类显示名称已被使用。'));
                return;
            }
            addingEmotion.value = true;
            try {
                const newCat = {
                    key,
                    name: displayName,
                    desc: String(newEmotion.desc || '').trim(),
                };
                const currentList = [...availableEmotions.value];
                const existingIdx = currentList.findIndex((c) => c.key === newCat.key);
                if (existingIdx >= 0) {
                    if (editingEmotionKey.value !== newCat.key && !await showConfirm(
                        t('pages.dashboard.confirm.update_existing_category', 'Category {key} already exists. Update it?')
                            .replace('{key}', newCat.key)
                    )) {
                        addingEmotion.value = false;
                        return;
                    }
                    currentList[existingIdx] = newCat;
                } else {
                    currentList.push(newCat);
                }

                const res = await apiFetch('api/categories', {
                    method: 'POST',
                    body: JSON.stringify({ categories: currentList }),
                });
                const data = await res.json();

                if (data.success) {
                    await fetchEmotions();
                    await fetchImages(1);
                    editingEmotionKey.value = '';
                    newEmotion.key = '';
                    newEmotion.name = '';
                    newEmotion.desc = '';
                } else {
                    showAlert(data.error || t('pages.dashboard.alerts.add_failed', 'Add failed.'));
                }
            } catch (e) {
                showAlert(`${t('pages.dashboard.alerts.action_failed', 'Action failed')}: ${e.message}`);
            } finally {
                addingEmotion.value = false;
            }
        };

        const characterLabel = (key) => {
            if (!key) return t('pages.dashboard.characters.unassigned', '通用表情库');
            const found = characters.value.find((item) => item.key === key);
            return found ? found.name : key;
        };

        const loadCharacterPersonas = async () => {
            personaBindingError.value = '';
            try {
                const res = await apiFetch('api/characters/personas');
                const data = await res.json();
                if (!res.ok || !data.success) throw new Error(data.error || 'Failed to load personas');
                personaIds.value = data.personas || [];
                personaMapping.value = data.mapping || {};
                personaIsolation.value = !!data.isolation;
            } catch (e) {
                personaBindingError.value = e.message;
            }
        };
        const characterPersonas = (key) => [...new Set([...personaIds.value, ...Object.keys(personaMapping.value)])]
            .filter((id) => String(Object.prototype.hasOwnProperty.call(personaMapping.value, id)
                ? personaMapping.value[id] : id).trim().toLowerCase() === key);
        const personaOwnerLabel = (id) => {
            const owner = String(Object.prototype.hasOwnProperty.call(personaMapping.value, id)
                ? personaMapping.value[id] : id).trim().toLowerCase();
            const character = characters.value.find((item) => item.key === owner);
            return character ? character.name || character.key : '';
        };
        const saveCharacterPersona = async (id, key) => {
            if (!id || personaBindingBusy.value) return;
            personaBindingBusy.value = true;
            personaBindingError.value = '';
            try {
                const res = await apiFetch('api/characters/personas', {
                    method: 'POST', body: JSON.stringify({ persona_id: id, character: key }),
                });
                const data = await res.json();
                if (!res.ok || !data.success) throw new Error(data.error || 'Failed to save persona');
                personaIds.value = data.personas || [];
                personaMapping.value = data.mapping || {};
                if (key) personaSelections[key] = '';
            } catch (e) {
                personaBindingError.value = e.message;
            } finally {
                personaBindingBusy.value = false;
            }
        };
        const setPersonaIsolation = async (enabled, control) => {
            if (personaBindingBusy.value) return;
            personaBindingBusy.value = true;
            personaBindingError.value = '';
            try {
                const res = await apiFetch('api/characters/personas', {
                    method: 'POST', body: JSON.stringify({ isolation: enabled }),
                });
                const data = await res.json();
                if (!res.ok || !data.success) throw new Error(data.error || 'Failed to update setting');
                personaIsolation.value = !!data.isolation;
            } catch (e) {
                control.checked = personaIsolation.value;
                personaBindingError.value = e.message;
            } finally {
                personaBindingBusy.value = false;
            }
        };
        const openCharactersModal = () => {
            charactersOpen.value = true;
            loadCharacterPersonas();
        };

        const closeCharactersModal = () => {
            charactersOpen.value = false;
        };

        const addCharacter = async () => {
            const key = String(newCharacter.key || '').trim().toLowerCase();
            if (!key) return;
            addingCharacter.value = true;
            try {
                const currentList = characters.value.map((item) => ({
                    key: item.key,
                    name: item.name,
                    desc: item.desc || '',
                }));
                const existingIdx = currentList.findIndex((item) => item.key === key);
                const next = { key, name: String(newCharacter.name || '').trim() || key, desc: '' };
                if (existingIdx >= 0) currentList[existingIdx] = next;
                else currentList.push(next);
                const res = await apiFetch('api/characters', {
                    method: 'POST',
                    body: JSON.stringify({ characters: currentList }),
                });
                const data = await res.json();
                if (data.success) {
                    characters.value = data.characters || currentList;
                    newCharacter.key = '';
                    newCharacter.name = '';
                    await fetchImages(currentPage.value);
                } else {
                    showAlert(data.error || t('pages.dashboard.alerts.add_failed', 'Add failed.'));
                }
            } catch (e) {
                showAlert(`${t('pages.dashboard.alerts.action_failed', 'Action failed')}: ${e.message}`);
            } finally {
                addingCharacter.value = false;
            }
        };

        const deleteCharacter = async (item) => {
            if (!item?.key) return;
            if (!await showConfirm(
                t('pages.dashboard.confirm.delete_character', '确定删除角色 {key}？表情包文件会保留，只去掉角色标记。')
                    .replace('{key}', item.key)
            )) return;
            deletingCharacterKey.value = item.key;
            try {
                const res = await apiFetch('api/characters/delete', {
                    method: 'POST',
                    body: JSON.stringify({ key: item.key }),
                });
                const data = await res.json().catch(() => ({}));
                if (res.ok && data.success) {
                    if (selectedCharacter.value === item.key) selectedCharacter.value = '';
                    await fetchImages(1);
                } else {
                    showAlert(data.error || t('pages.dashboard.alerts.delete_failed', 'Delete failed.'));
                }
            } catch (e) {
                showAlert(`${t('pages.dashboard.alerts.action_failed', 'Action failed')}: ${e.message}`);
            } finally {
                deletingCharacterKey.value = '';
            }
        };

        const deleteEmotion = async (cat) => {
            if (!cat?.key) return;
            if (!await showConfirm(
                t(
                    'pages.dashboard.confirm.delete_category',
                    'Delete category {key}? Images in this category will be deleted permanently.'
                ).replace('{key}', cat.key)
            ))
                return;
            deletingEmotionKey.value = cat.key;
            try {
                const res = await apiFetch('api/categories/delete', {
                    method: 'POST',
                    body: JSON.stringify({ key: cat.key }),
                });
                const data = await res.json().catch(() => ({}));
                if (res.ok && data.success) {
                    if (selectedCategory.value === cat.key) selectedCategory.value = '';
                    if (editForm.category === cat.key) editForm.category = '';
                    if (previewItem.value && previewItem.value.category === cat.key)
                        previewItem.value.category = 'unknown';
                    fetchEmotions();
                    refreshView();
                } else {
                    showAlert(data.error || t('pages.dashboard.alerts.delete_failed', 'Delete failed.'));
                }
            } catch (e) {
                showAlert(`${t('pages.dashboard.alerts.action_failed', 'Action failed')}: ${e.message}`);
            } finally {
                deletingEmotionKey.value = '';
            }
        };

        const formatDate = (timestamp) => {
            if (!timestamp) return t('pages.dashboard.messages.unknown', 'Unknown');
            const date = new Date(timestamp * 1000);
            return date.toLocaleString(resolveUiLocale(), {
                year: 'numeric',
                month: '2-digit',
                day: '2-digit',
                hour: '2-digit',
                minute: '2-digit',
            });
        };

        // 图片元数据展示辅助
        const formatBytes = (bytes) => {
            if (!bytes && bytes !== 0) return '';
            const n = Number(bytes);
            if (!Number.isFinite(n) || n < 0) return '';
            if (n < 1024) return n + ' B';
            if (n < 1024 * 1024) return (n / 1024).toFixed(1) + ' KB';
            return (n / 1024 / 1024).toFixed(1) + ' MB';
        };

        const formatAddMethod = (method) => {
            const map = {
                auto: t('pages.dashboard.fields.add_method_auto', '自动收集'),
                manual: t('pages.dashboard.fields.add_method_manual', '手动入库'),
                llm: t('pages.dashboard.fields.add_method_llm', 'LLM 入库'),
                api: t('pages.dashboard.fields.add_method_api', 'API 入库'),
                external_import: t('pages.dashboard.fields.add_method_external', 'External import'),
            };
            return map[method] || t('pages.dashboard.fields.add_method_unknown', '未知');
        };

        const syncThemeFromContext = (context = null) => {
            const nextContext = context || bridge?.getContext?.() || {};
            if (typeof nextContext?.isDark === 'boolean') {
                contextIsDark.value = nextContext.isDark;
            }
            applyTheme();
            localeVersion.value += 1;
            updateDocumentMeta();
        };

        let resizeTimer = null;
        const handleResize = () => {
            closeContextMenu();
            clearTimeout(resizeTimer);
            resizeTimer = setTimeout(() => {
                updatePageSize();
                if (activeSection.value === 'library') {
                    fetchImages(1);
                }
            }, 300);
        };
        onMounted(() => {
            const pollPending = async () => {
                if (pendingPollStopped) return;
                if (activeSection.value === 'pending') {
                    await fetchPendingStats();
                    await fetchPendingImages(pendingCurrentPage.value, true);
                }
                if (!pendingPollStopped) pendingPollTimer = setTimeout(pollPending, 3000);
            };
            pendingPollTimer = setTimeout(pollPending, 3000);
            updateDocumentMeta();
            syncThemeFromContext();
            applyTheme();
            bridge?.onContext?.((context) => {
                syncThemeFromContext(context);
            });
            updatePageSize();
            window.addEventListener('keydown', handleKeydown);
            window.addEventListener('resize', handleResize, { passive: true });
            window.addEventListener('click', closeThemePicker);
            window.addEventListener('click', closeContextMenu);
            window.addEventListener('scroll', closeContextMenu, { capture: true, passive: true });
            window.addEventListener('scroll', onBiliScroll, { passive: true });
            window.addEventListener('click', closeBiliPopovers);
            biliBannerTimer = setInterval(() => {
                if (isBiliTheme.value) biliBannerIndex.value = (biliBannerIndex.value + 1) % 3;
            }, 6500);
            imgObserver = new IntersectionObserver((entries) => {
                entries.forEach((entry) => {
                    if (entry.isIntersecting) {
                        const hash = entry.target.dataset.hash;
                        if (hash) loadImageData(hash);
                        imgObserver.unobserve(entry.target);
                        entry.target.dataset.observed = '';
                    }
                });
            }, { rootMargin: '200px' });
            checkHealth();
            loadDashboardPrefs();
            loadAll();
            reanalysis.restore();
        });

        onUnmounted(() => {
            reanalysis.dispose();
            pendingPollStopped = true;
            clearTimeout(pendingPollTimer);
            window.removeEventListener('keydown', handleKeydown);
            window.removeEventListener('resize', handleResize);
            window.removeEventListener('click', closeThemePicker);
            window.removeEventListener('click', closeContextMenu);
            window.removeEventListener('scroll', closeContextMenu, true);
            window.removeEventListener('scroll', onBiliScroll);
            window.removeEventListener('click', closeBiliPopovers);
            clearInterval(biliBannerTimer);
            biliBannerTimer = null;
            if (biliScrollRaf) { cancelAnimationFrame(biliScrollRaf); biliScrollRaf = 0; }
            if (imgObserver) imgObserver.disconnect();
            clearTimeout(resizeTimer);
            clearTimeout(searchTimeout);
            sourceActions.stopPolling();
        });

        return {
            activeSection,
            isBiliTheme,
            biliHeaderScrolled,
            biliShowBackTop,
            biliMoreOpen,
            biliSearchOpen,
            biliHotKeywords,
            biliPages,
            pendingPages,
            biliPanelOpen,
            biliPanelType,
            biliHistory,
            biliHistoryLoading,
            openBiliStudio,
            openBiliHistory,
            closeBiliPanel,
            openBiliHistoryItem,
            goBiliPage,
            submitBiliSearch,
            quickBiliSearch,
            scrollBiliTop,
            biliBannerIndex,
            nextBiliBanner,
            biliTab,
            biliHeroIndex,
            biliHeroSlides,
            biliHot,
            biliRank,
            biliRecent,
            nextBiliHero,
            prevBiliHero,
            goBiliLibrary,
            goBiliFavorites,
            goBiliAll,
            goBiliHot,
            setBiliTab,
            scrollBiliTo,
            showAlert,
            sidebarOpen,
            sidebarCollapsed,
            toggleSidebarCollapsed,
            switchSection,
            images,
            categories,
            stats,
            setupInfo,
            loading,
            searchQuery,
            selectedCategory,
            selectedCharacter,
            selectedLibrary,
            libraryTitle,
            retentionLabel,
            selectLibrary,
            libraries,
            automaticLimit,
            characters,
            unassignedCharacterCount,
            selectLibraryCharacter,
            characterLabel,
            sortBy,
            currentPage,
            pageSize,
            total,
            pendingImages,
            pendingTotal,
            pendingCategoryTotal,
            pendingCategories,
            pendingStats,
            pendingLoading,
            pendingApproving,
            pendingStatusLabel,
            pendingSearchQuery,
            pendingCategory,
            pendingCurrentPage,
            pendingPageSize,
            pendingBatchMode,
            pendingSelectedImages,
            fetchPendingImages,
            selectLibraryCategory,
            selectPendingCategory,
            getCategoryName,
            fetchPendingStats,
            pendingDebouncedSearch,
            approvePending,
            rejectPending,
            approvePendingBatch,
            rejectPendingBatch,
            togglePendingBatchMode,
            togglePendingSelection,
            allPendingSelected,
            toggleSelectAllPending,

            // 审核区元数据编辑
            pendingEditOpen,
            pendingEditId,
            pendingEditForm,
            openPendingEdit,
            closePendingEdit,
            savePendingEdit,
            parseListField,

            previewOpen,
            previewItem,
            previewSource,
            previewListLength,
            isEditing,
            savingEdit,
            newEditEmotion,
            newEditTag,
            newEditScene,
            addEditEmotion,
            removeEditEmotion,
            addEditLabel,
            removeEditLabel,
            parseSceneList,
            libraryCategoryTotal,
            editForm,
            vlmReanalysisLoading,
            vlmReanalysisApplying,
            vlmReanalysisError,
            vlmReanalysisResult,
            openPreview,
            openPendingPreview,
            closePreview,
            prevImage,
            nextImage,
            approvePreviewPending,
            rejectPreviewPending,
            editPreviewPending,
            startEdit,
            cancelEdit,
            saveEdit,
            reanalyzePreview,
            applyReanalysis,
            formatAnalysisValue,

            isBatchMode,
            selectedImages,
            reanalysisJob, reanalysisOpen, reanalysisError, reanalysisSubmitting,
            reanalysisBusy, startBatchReanalysis, startMissingReanalysis,
            retryBatchReanalysis, cancelBatchReanalysis,
            reanalysisReady, reanalysisHash, reanalysisResult, reanalysisImage, reanalysisLoading,
            selectReanalysisResult, saveReanalysisResult, discardReanalysisResult,
            saveAllReanalysisResults, discardAllReanalysisResults,
            contextMenu,
            openContextMenu,
            closeContextMenu,
            runContextAction,
            batchMoveOpen,
            batchTargetCategory,
            batchScopeOpen,
            batchScopeMode,
            toggleBatchMode,
            toggleSelection,
            selectAll,
            runStorageCleanup,
            handleBatchDelete,
            openBatchMoveModal,
            closeBatchMoveModal,
            confirmBatchMove,
            batchCharacterOpen,
            batchTargetCharacter,
            openBatchCharacterModal,
            closeBatchCharacterModal,
            confirmBatchCharacter,
            charactersOpen,
            personaIds,
            personaIsolation,
            setPersonaIsolation,
            personaSelections,
            personaBindingBusy,
            personaBindingError,
            characterPersonas,
            personaOwnerLabel,
            saveCharacterPersona,
            newCharacter,
            addingCharacter,
            deletingCharacterKey,
            openCharactersModal,
            closeCharactersModal,
            addCharacter,
            deleteCharacter,
            openBatchScopeModal,
            closeBatchScopeModal,
            confirmBatchScope,
            repairSelectedScope,

            uploadOpen,
            uploading,
            uploadFile,
            uploadPreviewUrl,
            uploadError,
            uploadForm,
            availableEmotions,
            analysisScenes,
            isSceneSelected,
            toggleScene,
            openUploadModal,
            closeUploadModal,
            handleFileSelect,
            submitUpload,

            analyzing,
            analyzeImage,

            batchUploadOpen,
            batchUploading,
            batchFolderMode,
            batchDragActive,
            batchFiles,
            batchPreviews,
            batchUploadError,
            batchUploadForm,
            batchTaskId,
            batchTaskStatus,
            batchTaskTotal,
            batchTaskProcessed,
            batchTaskSuccess,
            batchTaskFailed,
            openBatchUploadModal,
            closeBatchUploadModal,
            batchFileInput,
            batchFolderInput,
            triggerBatchFileInput,
            clearBatchFiles,
            handleBatchFileSelect,
            onBatchDragEnter,
            onBatchDragOver,
            onBatchDragLeave,
            onBatchDrop,
            formatBatchSize,
            submitBatchUpload,
            resetBatchUpload,

            sourceOpen,
            sourceLoading,
            sourceList,
            sourceInspection,
            sourceSelected,
            sourceFile,
            sourceError,
            sourceCategoryMap,
            sourceForm,
            sourceDefaults,
            sourceJob,
            openSourceModal,
            closeSourceModal,
            fetchSources,
            handleSourceFile,
            inspectExternalApi,
            inspectSource,
            startSourceImport,
            syncSource,
            inspectGitHubSource,
            cancelSourceJob,
            forgetSource,

            emotionsOpen,
            newEmotion,
            editingEmotionKey,
            addingEmotion,
            deletingEmotionKey,
            categoryCountFor,
            startEditEmotion,
            cancelEditEmotion,
            openEmotionsModal,
            closeEmotionsModal,
            addEmotion,
            deleteEmotion,
            hasActiveLibraryFilters,
            clearLibraryFilters,
            clearLibrarySearch,
            clearPendingSearch,

            fetchImages,
            debouncedSearch,
            deleteImage,
            toggleScope,
            prevPage,
            nextPage,
            refreshView,
            formatDate,
            formatBytes,
            formatAddMethod,
            formatOriginTarget,
            formatItemOrigin,
            getScopeLabel,
            PLACEHOLDER,
            imageDataUrls,
            originalDataUrls,
            loadOriginalImage,
            onItemSlotEnter,
            previewLoading,
            downloadImage,

            favoriteCount,
            toggleFavorite,
            batchSetFavorite,
            healthStatus,
            hashToColor,
            localeVersion,
            t,
            getHealthText,

            confirmOpen,
            confirmMessage,
            onConfirmYes,
            onConfirmNo,
            promptOpen,
            promptMessage,
            promptValue,
            onPromptOk,
            onPromptCancel,
            toastOpen,
            toastMessage,
            toastType,

            // 主题选择 / 视图模式 / 分类 accent
            themeMode,
            effectiveTheme,
            isFalloutTheme,
            isMinecraftTheme,
            foTab,
            foPhosphor,
            foFocusedHash,
            foInspectItem,
            setFoPhosphor,
            cycleFoPhosphor,
            switchFoTab,
            jumpFoCategory,
            mcHeroIndex,
            mcHeroSlides,
            mcTotalPages,
            mcPendingTotalPages,
            mcFeaturedItem,
            stepMcHero,
            THEME_OPTIONS,
            originalThemeOptions,
            gameThemeOptions,
            specialThemeOptions,
            setThemeMode,
            themePickerOpen,
            hudHpPct,
            hudApPct,
            hudXpPct,
            viewMode,
            setViewMode,
            catAccent,

            // 预览缩放
            previewZoom,
            isPanning,
            previewTransform,
            onPreviewWheel,
            startPan,
            toggleZoom,

            // 审核区键盘焦点
            focusedPendingId,
        };
    },
    template: TEMPLATE,
}).mount('#app');
