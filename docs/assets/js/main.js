/* =====================================================
   Airbnb Sentiment Analysis — Dashboard logic
   Loads listings.json, renders KPIs, podium, sortable
   table, and Chart.js histogram + top/bottom chart.
   ===================================================== */

(function () {
    'use strict';

    const DATA_URL = 'data/listings.json';

    let allListings = [];
    let viewListings = [];
    let sortKey = 'sentiment_score';
    let sortDir = 'desc';

    document.addEventListener('DOMContentLoaded', init);

    async function init() {
        initNavbar();
        initBackToTop();
        try {
            const data = await loadData();
            renderKPIs(data.summary, data.generated_at);
            allListings = data.listings || [];
            viewListings = [...allListings];
            renderPodium(allListings);
            renderTable(viewListings);
            renderCharts(allListings);
            wireTableControls();
        } catch (err) {
            console.error('Failed to load dashboard data:', err);
            showError(err);
        }
    }

    /* ---------- Data ---------- */

    async function loadData() {
        const res = await fetch(DATA_URL, { cache: 'no-cache' });
        if (!res.ok) throw new Error(`Failed to fetch ${DATA_URL} (${res.status})`);
        return res.json();
    }

    function showError(err) {
        const body = document.getElementById('rankingsBody');
        if (body) {
            body.innerHTML = `
                <tr><td colspan="6" class="loading">
                    <i class="fas fa-exclamation-triangle"></i>
                    Could not load data. ${escapeHtml(err.message)}
                </td></tr>`;
        }
    }

    /* ---------- KPIs ---------- */

    function renderKPIs(summary, generatedAt) {
        if (!summary) return;
        document.getElementById('kpi-listings').textContent = formatInt(summary.total_listings);
        document.getElementById('kpi-reviews').textContent = formatInt(summary.total_reviews);
        document.getElementById('kpi-avg-sentiment').textContent =
            (summary.avg_sentiment >= 0 ? '+' : '') + summary.avg_sentiment.toFixed(3);

        const positivePct =
            summary.total_listings > 0
                ? Math.round((summary.positive_listings / summary.total_listings) * 100)
                : 0;
        document.getElementById('kpi-positive-pct').textContent = positivePct + '%';

        if (generatedAt) {
            const d = new Date(generatedAt);
            document.getElementById('generated-at').textContent =
                d.toLocaleDateString(undefined, {
                    year: 'numeric',
                    month: 'short',
                    day: 'numeric',
                });
        }
    }

    /* ---------- Podium (Top 3) ---------- */

    function renderPodium(listings) {
        const top3 = [...listings]
            .sort((a, b) => b.sentiment_score - a.sentiment_score)
            .slice(0, 3);

        const slots = [
            { id: 'podium-1', medal: '🥇', data: top3[0] },
            { id: 'podium-2', medal: '🥈', data: top3[1] },
            { id: 'podium-3', medal: '🥉', data: top3[2] },
        ];

        slots.forEach(({ id, medal, data }) => {
            const el = document.getElementById(id);
            if (!el) return;
            if (!data) {
                el.style.display = 'none';
                return;
            }
            el.innerHTML = `
                <div class="medal">${medal}</div>
                <div class="listing-id">Listing ${escapeHtml(String(data.listing_id))}</div>
                <div class="score">${formatScore(data.sentiment_score)}</div>
                <div class="reviews-count">${formatInt(data.review_count)} reviews</div>
            `;
        });
    }

    /* ---------- Table ---------- */

    function renderTable(listings) {
        const body = document.getElementById('rankingsBody');
        const ranked = [...listings].sort((a, b) => sortRows(a, b));

        document.getElementById('totalCount').textContent = formatInt(allListings.length);
        document.getElementById('visibleCount').textContent = formatInt(listings.length);

        if (ranked.length === 0) {
            body.innerHTML = `<tr><td colspan="6" class="loading">No listings match your filters.</td></tr>`;
            return;
        }

        body.innerHTML = ranked
            .map((l, i) => {
                const score = l.sentiment_score;
                const scoreClass =
                    score > 0.3 ? 'score-pos' : score < 0 ? 'score-neg' : 'score-neutral';
                const barWidth = Math.min(100, Math.max(2, Math.abs(score) * 100));
                const barClass = score >= 0 ? 'positive' : 'negative';

                const positiveChips = (l.top_positive || [])
                    .slice(0, 4)
                    .map(f => `<span class="feature-chip">${escapeHtml(f.noun)}</span>`)
                    .join('');

                return `
                    <tr>
                        <td class="rank-cell">${i + 1}</td>
                        <td class="listing-cell">${escapeHtml(String(l.listing_id))}</td>
                        <td class="score-cell ${scoreClass}">${formatScore(score)}</td>
                        <td>${formatInt(l.review_count)}</td>
                        <td>
                            <div class="bar-container">
                                <div class="bar-fill ${barClass}" style="width:${barWidth}%"></div>
                            </div>
                        </td>
                        <td>
                            <div class="feature-chips">${positiveChips || '<span class="feature-chip">&mdash;</span>'}</div>
                        </td>
                    </tr>`;
            })
            .join('');
    }

    function sortRows(a, b) {
        let av = a[sortKey];
        let bv = b[sortKey];
        if (sortKey === 'rank') {
            av = a.sentiment_score;
            bv = b.sentiment_score;
        }
        if (av === bv) return 0;
        const cmp = av < bv ? -1 : 1;
        return sortDir === 'asc' ? cmp : -cmp;
    }

    function wireTableControls() {
        // Sortable headers
        document.querySelectorAll('.rankings-table th.sortable').forEach(th => {
            th.addEventListener('click', () => {
                const key = th.dataset.key;
                if (sortKey === key) {
                    sortDir = sortDir === 'asc' ? 'desc' : 'asc';
                } else {
                    sortKey = key;
                    sortDir = key === 'rank' ? 'asc' : 'desc';
                }
                document.querySelectorAll('.rankings-table th.sortable').forEach(t => {
                    t.classList.remove('asc', 'desc');
                });
                th.classList.add(sortDir);
                renderTable(viewListings);
            });
        });

        // Search + filter
        const searchInput = document.getElementById('searchInput');
        const filterSelect = document.getElementById('filterSelect');

        const applyFilters = () => {
            const q = searchInput.value.trim().toLowerCase();
            const f = filterSelect.value;
            viewListings = allListings.filter(l => {
                if (q && !String(l.listing_id).toLowerCase().includes(q)) return false;
                if (f === 'positive' && l.sentiment_score < 0) return false;
                if (f === 'negative' && l.sentiment_score >= 0) return false;
                return true;
            });
            renderTable(viewListings);
        };

        searchInput.addEventListener('input', applyFilters);
        filterSelect.addEventListener('change', applyFilters);

        // Initialize header indicator on default sort
        const defaultHeader = document.querySelector(
            `.rankings-table th[data-key="${sortKey}"]`
        );
        if (defaultHeader) defaultHeader.classList.add(sortDir);
    }

    /* ---------- Charts (Chart.js) ---------- */

    function renderCharts(listings) {
        if (typeof Chart === 'undefined') return;

        // Theme defaults
        Chart.defaults.color = '#a0a0b8';
        Chart.defaults.borderColor = 'rgba(255,255,255,0.08)';
        Chart.defaults.font.family = "Inter, system-ui, sans-serif";

        renderHistogram(listings);
        renderTopBottom(listings);
    }

    function renderHistogram(listings) {
        const ctx = document.getElementById('histogramChart');
        if (!ctx) return;

        // Bin scores into 10 buckets across [-1, 1]
        const numBins = 10;
        const min = -1;
        const max = 1;
        const binSize = (max - min) / numBins;
        const bins = new Array(numBins).fill(0);

        listings.forEach(l => {
            const score = Math.max(min, Math.min(max, l.sentiment_score));
            let idx = Math.floor((score - min) / binSize);
            if (idx === numBins) idx = numBins - 1;
            bins[idx]++;
        });

        const labels = bins.map((_, i) => {
            const lo = (min + i * binSize).toFixed(1);
            const hi = (min + (i + 1) * binSize).toFixed(1);
            return `${lo}–${hi}`;
        });

        const colors = bins.map((_, i) => {
            const center = min + (i + 0.5) * binSize;
            if (center > 0.3) return 'rgba(16, 185, 129, 0.85)';
            if (center > 0) return 'rgba(167, 139, 250, 0.85)';
            if (center > -0.3) return 'rgba(245, 158, 11, 0.85)';
            return 'rgba(239, 68, 68, 0.85)';
        });

        new Chart(ctx, {
            type: 'bar',
            data: {
                labels,
                datasets: [{
                    label: 'Listings',
                    data: bins,
                    backgroundColor: colors,
                    borderColor: colors.map(c => c.replace('0.85', '1')),
                    borderWidth: 1,
                    borderRadius: 6,
                }],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false },
                    tooltip: {
                        backgroundColor: '#11111d',
                        borderColor: 'rgba(124,58,237,0.4)',
                        borderWidth: 1,
                        callbacks: {
                            title: items => `Score range: ${items[0].label}`,
                            label: item => `${item.parsed.y} listings`,
                        },
                    },
                },
                scales: {
                    x: { grid: { display: false }, title: { display: true, text: 'Sentiment Score' } },
                    y: { beginAtZero: true, ticks: { precision: 0 }, title: { display: true, text: 'Number of Listings' } },
                },
            },
        });
    }

    function renderTopBottom(listings) {
        const ctx = document.getElementById('topBottomChart');
        if (!ctx) return;

        const sorted = [...listings].sort((a, b) => b.sentiment_score - a.sentiment_score);
        const top = sorted.slice(0, 15);
        const bottom = sorted.slice(-15).reverse();

        const labels = [
            ...top.map(l => `🏆 ${l.listing_id}`),
            ...bottom.map(l => `⚠ ${l.listing_id}`),
        ];
        const data = [
            ...top.map(l => l.sentiment_score),
            ...bottom.map(l => l.sentiment_score),
        ];
        const colors = data.map(d => (d >= 0 ? 'rgba(16, 185, 129, 0.85)' : 'rgba(239, 68, 68, 0.85)'));

        new Chart(ctx, {
            type: 'bar',
            data: {
                labels,
                datasets: [{
                    label: 'Sentiment',
                    data,
                    backgroundColor: colors,
                    borderColor: colors.map(c => c.replace('0.85', '1')),
                    borderWidth: 1,
                    borderRadius: 4,
                }],
            },
            options: {
                indexAxis: 'y',
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false },
                    tooltip: {
                        backgroundColor: '#11111d',
                        borderColor: 'rgba(124,58,237,0.4)',
                        borderWidth: 1,
                        callbacks: {
                            label: item => `Score: ${item.parsed.x.toFixed(4)}`,
                        },
                    },
                },
                scales: {
                    x: { suggestedMin: -1, suggestedMax: 1, title: { display: true, text: 'Sentiment Score' } },
                    y: { ticks: { font: { size: 10 } } },
                },
            },
        });
    }

    /* ---------- Navbar / Back to top ---------- */

    function initNavbar() {
        const navbar = document.getElementById('navbar');
        if (!navbar) return;
        const handler = () => {
            if (window.scrollY > 30) navbar.classList.add('scrolled');
            else navbar.classList.remove('scrolled');
        };
        handler();
        window.addEventListener('scroll', handler, { passive: true });
    }

    function initBackToTop() {
        const btn = document.getElementById('backToTop');
        if (!btn) return;
        window.addEventListener('scroll', () => {
            if (window.scrollY > 600) btn.classList.add('visible');
            else btn.classList.remove('visible');
        }, { passive: true });
        btn.addEventListener('click', e => {
            e.preventDefault();
            window.scrollTo({ top: 0, behavior: 'smooth' });
        });
    }

    /* ---------- Helpers ---------- */

    function formatInt(n) {
        if (typeof n !== 'number') return '—';
        return n.toLocaleString();
    }

    function formatScore(s) {
        if (typeof s !== 'number') return '—';
        return (s >= 0 ? '+' : '') + s.toFixed(4);
    }

    function escapeHtml(str) {
        return String(str).replace(/[&<>"']/g, c => ({
            '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
        })[c]);
    }
})();
