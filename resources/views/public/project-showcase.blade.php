<!doctype html>
<html lang="en">

<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <meta name="description" content="A case study of a Laravel healthy food ordering application.">
    <title>Healthy Food Ordering | Project Case Study</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=DM+Serif+Display:ital@0;1&display=swap" rel="stylesheet">
    <style>
        :root {
            color-scheme: dark;
            --page: #171b18;
            --panel: #242a25;
            --panel-soft: #2d342e;
            --ink: #f2f1e9;
            --muted: #aab1a9;
            --line: #59615a;
            --green: #b7e26b;
            --coral: #ff806b;
            --font-body: 'DM Sans', sans-serif;
            --font-display: 'DM Serif Display', serif;
        }

        * { box-sizing: border-box; }
        html { background: var(--page); scroll-behavior: smooth; }
        body {
            margin: 0;
            color: var(--ink);
            font-family: var(--font-body);
            font-size: 15px;
            line-height: 1.55;
        }
        a { color: inherit; }
        .page-shell { width: min(1440px, 100% - 48px); margin: 32px auto; }
        .case-study {
            overflow: hidden;
            background: var(--panel);
            border: 1px solid #343b35;
        }
        .topbar, .footer {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 24px;
        }
        .topbar { min-height: 70px; padding: 0 42px; border-bottom: 1px solid var(--line); }
        .wordmark { display: flex; align-items: center; gap: 11px; font-size: 13px; font-weight: 700; }
        .wordmark-mark { display: grid; width: 30px; height: 30px; place-items: center; background: var(--green); color: var(--page); }
        .top-meta, .eyebrow, .section-label { color: var(--muted); font-size: 11px; font-weight: 700; letter-spacing: 1.2px; text-transform: uppercase; }
        .top-links { display: flex; align-items: center; gap: 20px; }
        .top-links a { font-size: 13px; text-decoration: none; }
        .top-links a:hover, .footer a:hover { color: var(--green); }
        .top-links .github-link { padding: 9px 13px; border: 1px solid var(--line); }
        .intro {
            display: grid;
            grid-template-columns: minmax(220px, .7fr) minmax(0, 1.7fr);
            gap: clamp(32px, 7vw, 112px);
            padding: clamp(36px, 6vw, 76px) clamp(28px, 6vw, 80px) 48px;
        }
        .project-title { margin: 20px 0 22px; font: 400 clamp(42px, 6vw, 76px)/.98 var(--font-display); letter-spacing: 0; }
        .project-title em { color: var(--green); font-weight: 400; }
        .project-kind { display: inline-flex; align-items: center; gap: 9px; color: var(--muted); font-size: 13px; }
        .project-kind::before { width: 7px; height: 7px; background: var(--coral); content: ''; }
        .intro-copy { padding-top: 6px; }
        .intro-copy > p { max-width: 760px; margin: 0 0 32px; color: #d3d8d1; font-size: clamp(16px, 1.7vw, 20px); line-height: 1.55; }
        .capabilities { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 25px 38px; }
        .capability { padding-top: 14px; border-top: 1px solid var(--line); }
        .capability h2 { margin: 0 0 7px; font-size: 14px; font-weight: 600; }
        .capability p { margin: 0; color: var(--muted); font-size: 13px; }
        .preview-section { padding: 0 clamp(28px, 6vw, 80px) 54px; }
        .section-heading { display: flex; align-items: end; justify-content: space-between; gap: 20px; margin-bottom: 18px; }
        .section-heading h2 { margin: 3px 0 0; font: 400 clamp(26px, 3vw, 36px)/1.1 var(--font-display); }
        .section-heading p { max-width: 390px; margin: 0; color: var(--muted); font-size: 12px; text-align: right; }
        .previews { display: grid; grid-template-columns: 1.25fr 1fr 1fr; gap: 14px; }
        .preview { position: relative; min-width: 0; min-height: 270px; overflow: hidden; background: var(--panel-soft); }
        .preview img { display: block; width: 100%; height: 100%; min-height: 270px; object-fit: cover; transition: transform 450ms ease; }
        .preview:hover img { transform: scale(1.035); }
        .preview:first-child img { object-position: center 54%; }
        .preview::after { position: absolute; inset: 35% 0 0; background: linear-gradient(transparent, rgb(15 19 16 / 88%)); content: ''; pointer-events: none; }
        .preview-caption { position: absolute; z-index: 1; right: 18px; bottom: 17px; left: 18px; display: flex; align-items: end; justify-content: space-between; gap: 12px; }
        .preview-caption strong { display: block; font-size: 14px; }
        .preview-caption span { color: #d1d6ce; font-size: 11px; }
        .preview-number { color: var(--green) !important; font-size: 12px !important; }
        .details {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 38px;
            margin: 0 clamp(28px, 6vw, 80px);
            padding: 28px 0 36px;
            border-top: 1px solid var(--line);
        }
        .details h2 { margin: 0 0 12px; font-size: 13px; font-weight: 700; }
        .details p { max-width: 520px; margin: 0; color: var(--muted); font-size: 13px; }
        .stack { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 14px; }
        .stack span { padding: 6px 10px; border: 1px solid var(--line); color: #dbe0d8; font-size: 11px; }
        .footer { min-height: 72px; padding: 16px clamp(28px, 6vw, 80px); border-top: 1px solid var(--line); color: var(--muted); font-size: 12px; }
        .footer a { color: var(--ink); text-decoration-color: var(--green); text-underline-offset: 4px; }

        @media (max-width: 760px) {
            .page-shell { width: min(100% - 24px, 640px); margin: 12px auto; }
            .topbar { min-height: 62px; padding: 0 20px; }
            .top-meta { display: none; }
            .top-links { gap: 13px; }
            .intro { grid-template-columns: 1fr; gap: 27px; padding: 36px 22px 38px; }
            .project-title { max-width: 500px; margin: 13px 0 15px; font-size: clamp(48px, 12vw, 68px); }
            .intro-copy > p { font-size: 16px; }
            .preview-section { padding: 0 22px 34px; }
            .previews { grid-template-columns: 1fr 1fr; }
            .preview:first-child { grid-column: 1 / -1; }
            .preview, .preview img { min-height: 220px; }
            .preview:first-child, .preview:first-child img { min-height: 290px; }
            .details { margin: 0 22px; }
            .footer { padding: 16px 22px; }
        }
        @media (max-width: 480px) {
            .page-shell { width: 100%; margin: 0; }
            .case-study { border-right: 0; border-left: 0; }
            .topbar { padding: 0 16px; }
            .top-links a { font-size: 12px; }
            .top-links .github-link { padding: 7px 9px; }
            .intro { padding-right: 18px; padding-left: 18px; }
            .capabilities, .details { grid-template-columns: 1fr; gap: 18px; }
            .preview-section { padding-right: 18px; padding-left: 18px; }
            .section-heading { align-items: start; flex-direction: column; }
            .section-heading p { text-align: left; }
            .previews { grid-template-columns: 1fr; }
            .preview:first-child { grid-column: auto; }
            .preview, .preview img, .preview:first-child, .preview:first-child img { min-height: 235px; }
            .details { margin: 0 18px; }
            .footer { align-items: start; flex-direction: column; gap: 5px; padding: 15px 18px; }
        }
        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after { scroll-behavior: auto !important; transition-duration: .01ms !important; }
        }
    </style>
</head>

<body>
    <main class="page-shell">
        <article class="case-study">
            <header class="topbar">
                <a class="wordmark" href="{{ route('public.home') }}" aria-label="Healthy Food project overview">
                    <span class="wordmark-mark" aria-hidden="true">+</span>
                    <span>PROJECT / 01</span>
                </a>
                <span class="top-meta">Selected work / Web application</span>
                <nav class="top-links" aria-label="Project links">
                    <a href="{{ route('public.home') }}">Live app</a>
                    <a class="github-link" href="https://github.com/ardhyantry/healthy-food-app" target="_blank" rel="noopener noreferrer">GitHub</a>
                </nav>
            </header>

            <section class="intro" aria-labelledby="project-title">
                <div>
                    <div class="eyebrow">Healthy Food Ordering</div>
                    <h1 class="project-title" id="project-title">Good food,<br><em>well managed.</em></h1>
                    <div class="project-kind">Laravel web application</div>
                </div>
                <div class="intro-copy">
                    <p>A healthy food ordering platform that brings menu discovery, nutrition details, and order management into one practical experience for customers and restaurant administrators.</p>
                    <div class="capabilities">
                        <div class="capability">
                            <h2>Customer ordering</h2>
                            <p>Browse categories, review meals, manage a cart, and complete checkout.</p>
                        </div>
                        <div class="capability">
                            <h2>Nutrition detail</h2>
                            <p>Explore ingredient composition and nutrition information for menu items.</p>
                        </div>
                        <div class="capability">
                            <h2>Restaurant admin</h2>
                            <p>Manage menus, categories, customers, orders, and transactions.</p>
                        </div>
                        <div class="capability">
                            <h2>Order lifecycle</h2>
                            <p>Track order status from checkout through preparation and fulfillment.</p>
                        </div>
                    </div>
                </div>
            </section>

            <section class="preview-section" aria-labelledby="preview-title">
                <div class="section-heading">
                    <div>
                        <div class="section-label">Product details</div>
                        <h2 id="preview-title">A closer look</h2>
                    </div>
                    <p>Food photography from the project's local menu and category library.</p>
                </div>
                <div class="previews">
                    <figure class="preview">
                        <img src="{{ asset('storage/images/categories/grains_bowl.jpg') }}" alt="Grain bowl from the healthy menu" loading="lazy">
                        <figcaption class="preview-caption"><span><strong>Menu discovery</strong>Healthy choices, clearly presented</span><span class="preview-number">01</span></figcaption>
                    </figure>
                    <figure class="preview">
                        <img src="{{ asset('image/menus/nasi-goreng.jpg') }}" alt="Prepared nasi goreng menu item" loading="lazy">
                        <figcaption class="preview-caption"><span><strong>Meal selection</strong>Dish detail and pricing</span><span class="preview-number">02</span></figcaption>
                    </figure>
                    <figure class="preview">
                        <img src="{{ asset('storage/images/categories/smoothies.jpg') }}" alt="Fresh smoothie from the menu categories" loading="lazy">
                        <figcaption class="preview-caption"><span><strong>Food categories</strong>More ways to explore</span><span class="preview-number">03</span></figcaption>
                    </figure>
                </div>
            </section>

            <section class="details" aria-label="Project details">
                <div>
                    <h2>Technology</h2>
                    <p>Built with Laravel and Blade, with a relational database powering the ordering and administration workflows.</p>
                    <div class="stack" aria-label="Technology stack">
                        <span>Laravel 10</span><span>PHP</span><span>MySQL</span><span>Blade</span><span>Tailwind CSS</span>
                    </div>
                </div>
                <div>
                    <h2>Source code</h2>
                    <p>Explore the repository for implementation details, setup instructions, and the complete feature set.</p>
                    <div class="stack"><a href="https://github.com/ardhyantry/healthy-food-app" target="_blank" rel="noopener noreferrer">github.com/ardhyantry/healthy-food-app</a></div>
                </div>
            </section>

            <footer class="footer">
                <span>Healthy Food Ordering Application</span>
                <a href="{{ route('public.home') }}">Visit the app</a>
            </footer>
        </article>
    </main>
</body>

</html>