#include "lfu_cache.h"

LFUCache::LFUCache(int capacity) {
    cap = capacity;
    size = 0;
}

int LFUCache::get(int key) {
    const auto it = cache.find(key);
    if (it == cache.end()) return -1;

    const int f = it->second.first;
    const auto iter = it->second.second;
    const auto kv = *iter;
    frequencies[f].erase(iter);
    if (frequencies[f].empty()) {
        frequencies.erase(f);
    }

    insert(key, f + 1, kv.second);
    return kv.second;
}

void LFUCache::put(int key, int value) {
    if (cap <= 0) {
        return;
    }
    const auto it = cache.find(key);
    if (it != cache.end()) {
        it->second.second->second = value;
        get(key);
        return;
    }
    if ((size_t)cap == cache.size()) evict();

    insert(key, 1, value);
}

int LFUCache::evict() {
    if (cache.empty()) return -1;
    auto least_frequent = frequencies.begin();
    auto& bucket = least_frequent->second;
    const auto victim = bucket.front();
    bucket.pop_front();
    if (bucket.empty()) frequencies.erase(least_frequent);
    cache.erase(victim.first);
    return victim.second;
}
