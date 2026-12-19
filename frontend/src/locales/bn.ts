// DRAFT - machine-assisted, requires native Bangla review before release
// Bengali (Bangla). Only the core interface is here; every key that is missing falls back to English
// (see fallbackLocale in ../i18n). Music and DAW terms that Bengali musicians use in English (BPM, MIDI, WAV) stay as they are.

import scoreStudio from './bn.scoreStudio'
import voiceLab from './voiceLab.bn'
import sourceRights from './sourceRights.bn'
import mixPro from './mixPro.bn'
import storageBn from './storage.bn'
import dataSafetyBn from './dataSafety.bn'
import systemBn from './system.bn'
import generationBn from './bn.generation'
import remixBn from './remix.bn'
import scoreStudio2Bn from './scoreStudio2.bn'
import machine from './bn.machine'
import studioPanelsBn from './studioPanels.bn'
import overflowBn from './bn.overflow'
import videoVlmBn from './videoVlm.bn'
import { mergeParts } from './mergeParts'

// Hand-reviewed strings below are authoritative. `machine` (generated, pending native review; see
// qa/i18n_bn/machine_translated_keys.json) only fills keys that are not translated here: mergeParts lets the later part win.
const base = {
  ...storageBn,
  ...dataSafetyBn,
  ...systemBn,
  common: {
    help: 'সাহায্য',
    helpPickExample: 'উদাহরণে ক্লিক করলে সেটি ঘরে বসে যাবে।',
    save: 'সংরক্ষণ করুন',
    cancel: 'বাতিল',
    rename: 'নাম বদলান',
    reset: 'রিসেট',
    close: 'বন্ধ করুন',
    loading: 'লোড হচ্ছে…',
    secondsUnit: 'সে',
  },
  header: {
    theme: { auto: 'স্বয়ংক্রিয় (সিস্টেম)', dark: 'ডার্ক', light: 'লাইট', title: 'থিম: {mode}। বদলাতে ক্লিক করুন' },
    models: 'মডেল ও সেটিংস',
    scoreStudio: 'স্কোর',
    voiceLab: 'ভয়েস',
    editor: 'এডিটর',
    home: 'হোম',
    create: 'তৈরি করুন',
    library: 'লাইব্রেরি',
    gpuFree: 'GPU খালি আছে',
    desc: {
      library: 'প্রতিটি গান: তৈরি, আপলোড করা ও এডিটর থেকে আনা',
      create: 'গান, ইনস্ট্রুমেন্টাল ও সাউন্ড',
      editor: 'মিক্সিং ও অ্যারেঞ্জিং',
      voiceLab: 'শিল্পী নথিভুক্ত করুন, রেকর্ড করুন, উৎস-তথ্যসহ এক্সপোর্ট',
    },
    navLabel: 'বিভাগসমূহ',
    language: 'ইন্টারফেসের ভাষা',
    languageCurrent: 'ইন্টারফেসের ভাষা: {name}',
    more: 'আরও: ভাষা, মডেল, সাহায্য',
    tagline: 'নিজের কম্পিউটারে তৈরি মৌলিক গান।',
    help: 'এটি কীভাবে কাজ করে',
    helpTitle: 'এটি কী ও কীভাবে কাজ করে',
  },
  footer: {
    local: 'গান এই কম্পিউটারেই তৈরি হয়',
    localHint: 'গানগুলো এই কম্পিউটারে চলা মডেল দিয়ে তৈরি হয়, কোনো ক্লাউড সার্ভিস দিয়ে নয়।',
    licenses: 'মডেল ও লাইসেন্স',
    about: 'সম্পর্কে',
    aboutTitle: 'L23 Music Studio সম্পর্কে',
    responsibility: 'আপনি যা প্রকাশ করেন এবং যে মডেল গানটি তৈরি করেছে তার লাইসেন্স যাচাই করা, তার দায়িত্ব আপনারই।',
  },
  scoreStudio,
  voiceLab,
  sourceRights,
  ...mixPro,
  ...generationBn,
  ...remixBn,
  ...scoreStudio2Bn,
}

export default mergeParts(machine, base, studioPanelsBn, overflowBn, videoVlmBn)
