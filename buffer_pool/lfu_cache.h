#pragma once

#include <unordered_map>
#include <list>
#include <map>

// key = table row id, value = buffer pool slot
class LFUCache {
    public:
        std::map<int, std::list<std::pair<int, int>>> frequencies;
        std::unordered_map<int, std::pair<int, std::list<std::pair<int, int>>::iterator>> cache;
        int cap;
        int size;

        LFUCache(int capacity);
        int get(int key);              // -1 on miss
        void put(int key, int value);
        int evict();                   // removes the LFU entry, returns its value (-1 if empty)

        void insert(int key, int frequency, int value) {
            frequencies[frequency].push_back({key, value});
            cache[key] = {frequency, --frequencies[frequency].end()};
        }
};
