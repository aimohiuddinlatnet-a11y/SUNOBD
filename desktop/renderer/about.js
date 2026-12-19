'use strict';
// About and licences screen (required by docs/FFMPEG_LICENSING.md). English and Bangla. The data comes from the main
// process (about:data): version, the licence files shipped in resources/legal, and manifest.json licences and pins.
(() => {
  const api = window.remiqora;
  const view = document.getElementById('view');
  const S = {
    en: {
      title: 'About L23 Music Studio and licences', version: 'Version', platform: 'System', gpu: 'GPU', gpuNone: 'not checked yet (the GPU check runs during the first setup)',
      own: 'L23 Music Studio makes music on this computer. Its own code is under the MIT licence.',
      upstreamH: 'Upstream',
      upstream: 'This desktop app and installer started from Remiqora (https://github.com/inikolax/remiqora), published under the MIT licence. Copyright (c) 2026 Nikolay Cherkashin (inikolax). The MIT notice is kept in the licence text below.',
      upstreamSha: 'Pinned upstream commit: not recorded yet (owner action, tracked in docs/INSTALLER.md).',
      ffmpegH: 'FFmpeg (LGPL)',
      ffmpeg: 'This software uses libraries from the FFmpeg project under the LGPLv3. FFmpeg is not inside the installer: the first run downloads one pinned, SHA-256-verified LGPL build ({ver}). It runs as a separate program, and you can replace its DLL files with another FFmpeg shared build. Source: https://github.com/FFmpeg/FFmpeg (commit c00b149001). No GPL or non-free build is used.',
      modelsH: 'Models and their licences',
      modelsLead: 'Models are downloaded only after you tick them and press Start. Their licences are not the MIT licence of this app.',
      colPart: 'Part', colLicence: 'Licence', colTerms: 'Terms to know',
      companyUseBlocked: 'Company use is blocked until written permission is obtained.',
      weightsLicenceCaveat: 'The licence of the pretrained weights has not been independently verified (B016).',
      none: 'none',
      textsH: 'Full texts', licence: 'L23 Music Studio licence (MIT)', thirdParty: 'Third-party notices', ffmpegDoc: 'FFmpeg licensing notes',
      missing: 'This text is not part of this build.',
      disclaimer: 'This page is information, not legal advice.',
    },
    bn: {
      title: 'L23 Music Studio সম্পর্কে ও লাইসেন্স', version: 'সংস্করণ', platform: 'সিস্টেম', gpu: 'জিপিইউ', gpuNone: 'এখনও যাচাই হয়নি (প্রথম সেটআপের সময় যাচাই হয়)',
      own: 'L23 Music Studio এই কম্পিউটারেই সঙ্গীত তৈরি করে। এর নিজস্ব কোড MIT লাইসেন্সের অধীন।',
      upstreamH: 'মূল প্রকল্প',
      upstream: 'এই ডেস্কটপ অ্যাপ ও ইনস্টলার Remiqora (https://github.com/inikolax/remiqora) থেকে শুরু হয়েছে, যা MIT লাইসেন্সে প্রকাশিত। কপিরাইট (c) ২০২৬ Nikolay Cherkashin (inikolax)। MIT নোটিশটি নিচের লাইসেন্স পাঠে রাখা আছে।',
      upstreamSha: 'মূল প্রকল্পের নির্দিষ্ট কমিট এখনও নথিভুক্ত হয়নি (মালিকের কাজ, docs/INSTALLER.md-এ ট্র্যাক করা)।',
      ffmpegH: 'FFmpeg (LGPL)',
      ffmpeg: 'এই সফটওয়্যার FFmpeg প্রকল্পের লাইব্রেরি LGPLv3 লাইসেন্সে ব্যবহার করে। FFmpeg ইনস্টলারের ভেতরে নেই: প্রথমবার চালানোর সময় একটি নির্দিষ্ট, SHA-256 দিয়ে যাচাই করা LGPL বিল্ড ({ver}) ডাউনলোড হয়। এটি আলাদা প্রোগ্রাম হিসেবে চলে, আর আপনি এর DLL ফাইলগুলো অন্য কোনো FFmpeg শেয়ার্ড বিল্ড দিয়ে বদলাতে পারেন। উৎস: https://github.com/FFmpeg/FFmpeg (কমিট c00b149001)। কোনো GPL বা নন-ফ্রি বিল্ড ব্যবহার করা হয় না।',
      modelsH: 'মডেল ও তাদের লাইসেন্স',
      modelsLead: 'আপনি টিক দিয়ে Start চাপার পরেই মডেল ডাউনলোড হয়। মডেলগুলোর লাইসেন্স এই অ্যাপের MIT লাইসেন্স নয়।',
      colPart: 'অংশ', colLicence: 'লাইসেন্স', colTerms: 'জেনে রাখার শর্ত',
      companyUseBlocked: 'লিখিত অনুমতি না পাওয়া পর্যন্ত কোম্পানির ব্যবহার নিষিদ্ধ।',
      weightsLicenceCaveat: 'প্রি-ট্রেইনড ওয়েটের লাইসেন্স স্বাধীনভাবে যাচাই করা হয়নি (B016)।',
      none: 'নেই',
      textsH: 'পূর্ণ পাঠ', licence: 'L23 Music Studio লাইসেন্স (MIT)', thirdParty: 'তৃতীয় পক্ষের নোটিশ', ffmpegDoc: 'FFmpeg লাইসেন্স নোট',
      missing: 'এই পাঠটি এই বিল্ডের অংশ নয়।',
      disclaimer: 'এই পৃষ্ঠা তথ্যের জন্য, আইনি পরামর্শ নয়।',
    },
  };
  let lang = (navigator.languages || [navigator.language || 'en']).some((l) => /^bn/i.test(l)) ? 'bn' : 'en';
  let data = null;
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
  const t = (k, vars = {}) => (S[lang][k] ?? S.en[k] ?? k).replace(/\{(\w+)\}/g, (_, v) => vars[v] ?? '');

  function render() {
    document.documentElement.lang = lang;
    document.title = t('title');
    for (const b of document.querySelectorAll('[data-lang]')) b.setAttribute('aria-pressed', String(b.dataset.lang === lang));
    if (!data) return;
    const rows = Object.entries(data.licences).filter(([k]) => !k.startsWith('_')).map(([id, l]) => {
      const terms = l.restriction ? t(l.restriction) : t('none');
      return `<tr><td data-h="${esc(t('colPart'))}">${esc(l.name)}</td><td data-h="${esc(t('colLicence'))}">${esc(l.licence)}</td><td data-h="${esc(t('colTerms'))}"${l.restriction ? ' class="warn"' : ''}>${esc(terms)}</td></tr>`;
    }).join('');
    const text = (key, label) => `<details><summary>${esc(label)}</summary><pre lang="en">${esc(data.legal[key] || t('missing'))}</pre></details>`;
    view.innerHTML = `
      <h1 tabindex="-1" id="title">${esc(t('title'))}</h1>
      <p class="meta" id="release-label">${esc(t('version'))} ${esc(data.releaseLabel || data.version)} · ${esc(t('platform'))} ${esc(data.platform)} · Electron ${esc(data.electron)}</p>
      <p class="meta" id="gpu-line">${esc(t('gpu'))}: ${esc(data.gpu ? `${data.gpu.arch ? data.gpu.arch + ' · ' : ''}${data.gpu.status} · ${data.gpu.message}` : t('gpuNone'))}</p>
      <p class="lead">${esc(t('own'))}</p>
      <h2>${esc(t('upstreamH'))}</h2>
      <p>${esc(t('upstream'))}</p><p class="notice">${esc(t('upstreamSha'))}</p>
      <h2>${esc(t('ffmpegH'))}</h2>
      <p>${esc(t('ffmpeg', { ver: data.ffmpegVersion }))}</p>
      <h2>${esc(t('modelsH'))}</h2>
      <p>${esc(t('modelsLead'))}</p>
      <table><thead><tr><th scope="col">${esc(t('colPart'))}</th><th scope="col">${esc(t('colLicence'))}</th><th scope="col">${esc(t('colTerms'))}</th></tr></thead><tbody>${rows}</tbody></table>
      <h2>${esc(t('textsH'))}</h2>
      ${text('LICENSE', t('licence'))}${text('THIRD_PARTY_NOTICES', t('thirdParty'))}${text('FFMPEG_LICENSING', t('ffmpegDoc'))}
      <p class="meta">${esc(t('disclaimer'))}</p>`;
  }
  document.addEventListener('click', (e) => {
    const b = e.target.closest('[data-lang]');
    if (b) { lang = b.dataset.lang; render(); }
  });
  api.aboutData().then((d) => { data = d; render(); const h = document.getElementById('title'); if (h) h.focus(); });
  render();
})();
