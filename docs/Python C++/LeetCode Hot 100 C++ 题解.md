# **LeetCode Hot 100 C++ 题解**

---

一、哈希表（4 题）

#1 两数之和

题目：返回两数下标使和为 target

```markdown
class Solution {
public:
    vector<int> twoSum(vector<int>& nums, int target) {
        unordered_map<int, int> mp;
        for (int i = 0; i < nums.size(); i++) {
            int complement = target - nums[i];
            if (mp.count(complement)) {
                return {mp[complement], i};
            }
            mp[nums[i]] = i;
        }
        return {};
    }
};
```

### #49 字母异位词分组

**题目**：将异位词分到同组

```cpp
class Solution {
public:
    vector<vector<string>> groupAnagrams(vector<string>& strs) {
        unordered_map<string, vector<string>> mp;
        for (string& s : strs) {
            string key = s;
            sort(key.begin(), key.end());
            mp[key].push_back(s);
        }
        vector<vector<string>> res;
        for (auto& p : mp) res.push_back(p.second);
        return res;
    }
};
```

### #128 最长连续序列

**题目**：O(n) 找最长连续数字序列长度

```cpp
class Solution {
public:
    int longestConsecutive(vector<int>& nums) {
        unordered_set<int> s(nums.begin(), nums.end());
        int res = 0;
        for (int x : s) {
            if (!s.count(x - 1)) {
                int cur = x;
                int len = 1;
                while (s.count(cur + 1)) {
                    cur++;
                    len++;
                }
                res = max(res, len);
            }
        }
        return res;
    }
};
```

### #136 只出现一次的数字

**题目**：非空数组，其他元素均出现两次，找出只出现一次的元素

```cpp
class Solution {
public:
    int singleNumber(vector<int>& nums) {
        int res = 0;
        for (int num : nums) res ^= num;
        return res;
    }
};
```

---

## 二、双指针（4 题）

### #283 移动零

**题目**：将 0 移到末尾，保持非零顺序

```cpp
class Solution {
public:
    void moveZeroes(vector<int>& nums) {
        int slow = 0;
        for (int fast = 0; fast < nums.size(); fast++) {
            if (nums[fast] != 0) {
                swap(nums[slow], nums[fast]);
                slow++;
            }
        }
    }
};
```

### #11 盛最多水的容器

**题目**：找两条线最大容水量

```cpp
class Solution {
public:
    int maxArea(vector<int>& height) {
        int l = 0, r = height.size() - 1;
        int res = 0;
        while (l < r) {
            int area = min(height[l], height[r]) * (r - l);
            res = max(res, area);
            if (height[l] < height[r]) l++;
            else r--;
        }
        return res;
    }
};
```

### #15 三数之和

**题目**：找出所有和为 0 的不重复三元组

```cpp
class Solution {
public:
    vector<vector<int>> threeSum(vector<int>& nums) {
        sort(nums.begin(), nums.end());
        vector<vector<int>> res;
        int n = nums.size();
        for (int i = 0; i < n - 2; i++) {
            if (i > 0 && nums[i] == nums[i - 1]) continue;
            int l = i + 1, r = n - 1;
            while (l < r) {
                int sum = nums[i] + nums[l] + nums[r];
                if (sum == 0) {
                    res.push_back({nums[i], nums[l], nums[r]});
                    while (l < r && nums[l] == nums[l + 1]) l++;
                    while (l < r && nums[r] == nums[r - 1]) r--;
                    l++; r--;
                } else if (sum < 0) {
                    l++;
                } else {
                    r--;
                }
            }
        }
        return res;
    }
};
```

### #42 接雨水

**题目**：计算能接多少雨水

```cpp
class Solution {
public:
    int trap(vector<int>& height) {
        int l = 0, r = height.size() - 1;
        int l_max = 0, r_max = 0;
        int res = 0;
        while (l < r) {
            if (height[l] < height[r]) {
                if (height[l] >= l_max) l_max = height[l];
                else res += l_max - height[l];
                l++;
            } else {
                if (height[r] >= r_max) r_max = height[r];
                else res += r_max - height[r];
                r--;
            }
        }
        return res;
    }
};
```

---

## 三、滑动窗口（3 题）

### #3 无重复字符的最长子串

**题目**：最长不含重复字符的子串长度

```cpp
class Solution {
public:
    int lengthOfLongestSubstring(string s) {
        unordered_set<char> window;
        int left = 0, res = 0;
        for (int right = 0; right < s.size(); right++) {
            while (window.count(s[right])) {
                window.erase(s[left]);
                left++;
            }
            window.insert(s[right]);
            res = max(res, right - left + 1);
        }
        return res;
    }
};
```

### #76 最小覆盖子串

**题目**：s 中包含 t 所有字符的最短子串

```cpp
class Solution {
public:
    string minWindow(string s, string t) {
        vector<int> need(128, 0);
        for (char c : t) need[c]++;
        int missing = t.size();
        int l = 0, start = 0, end = INT_MAX;
        for (int r = 0; r < s.size(); r++) {
            if (need[s[r]] > 0) missing--;
            need[s[r]]--;
            while (missing == 0) {
                if (r - l < end - start) {
                    start = l;
                    end = r;
                }
                need[s[l]]++;
                if (need[s[l]] > 0) missing++;
                l++;
            }
        }
        return end == INT_MAX ? "" : s.substr(start, end - start + 1);
    }
};
```

### #438 找到字符串中所有字母异位词

**题目**：返回 s 中所有 p 的异位词的起始索引

```cpp
class Solution {
public:
    vector<int> findAnagrams(string s, string p) {
        vector<int> need(26, 0), window(26, 0);
        for (char c : p) need[c - 'a']++;
        
        vector<int> res;
        int left = 0;
        for (int right = 0; right < s.size(); right++) {
            window[s[right] - 'a']++;
            if (right - left + 1 > p.size()) {
                window[s[left] - 'a']--;
                left++;
            }
            if (window == need) res.push_back(left);
        }
        return res;
    }
};
```

---

## 四、数组 / 前缀和 / 矩阵（13 题）

### #53 最大子数组和

**题目**：连续子数组最大和

```cpp
class Solution {
public:
    int maxSubArray(vector<int>& nums) {
        int cur = nums[0], res = nums[0];
        for (int i = 1; i < nums.size(); i++) {
            cur = max(nums[i], cur + nums[i]);
            res = max(res, cur);
        }
        return res;
    }
};
```

### #56 合并区间

**题目**：合并重叠区间

```cpp
class Solution {
public:
    vector<vector<int>> merge(vector<vector<int>>& intervals) {
        sort(intervals.begin(), intervals.end());
        vector<vector<int>> res;
        res.push_back(intervals[0]);
        for (int i = 1; i < intervals.size(); i++) {
            if (intervals[i][0] <= res.back()[1]) {
                res.back()[1] = max(res.back()[1], intervals[i][1]);
            } else {
                res.push_back(intervals[i]);
            }
        }
        return res;
    }
};
```

### #238 除自身以外数组的乘积

**题目**：输出每个位置除自身外的乘积，不用除法，O(n)

```cpp
class Solution {
public:
    vector<int> productExceptSelf(vector<int>& nums) {
        int n = nums.size();
        vector<int> res(n, 1);
        int prefix = 1;
        for (int i = 0; i < n; i++) {
            res[i] = prefix;
            prefix *= nums[i];
        }
        int suffix = 1;
        for (int i = n - 1; i >= 0; i--) {
            res[i] *= suffix;
            suffix *= nums[i];
        }
        return res;
    }
};
```

### #48 旋转图像

**题目**：顺时针旋转 n×n 矩阵 90°

```cpp
class Solution {
public:
    void rotate(vector<vector<int>>& matrix) {
        int n = matrix.size();
        for (int i = 0; i < n / 2; i++) {
            for (int j = i; j < n - 1 - i; j++) {
                int temp = matrix[i][j];
                matrix[i][j] = matrix[n-1-j][i];
                matrix[n-1-j][i] = matrix[n-1-i][n-1-j];
                matrix[n-1-i][n-1-j] = matrix[j][n-1-i];
                matrix[j][n-1-i] = temp;
            }
        }
    }
};
```

### #54 螺旋矩阵

**题目**：按顺时针螺旋顺序遍历矩阵

```cpp
class Solution {
public:
    vector<int> spiralOrder(vector<vector<int>>& matrix) {
        vector<int> res;
        int top = 0, bottom = matrix.size() - 1;
        int left = 0, right = matrix[0].size() - 1;
        while (top <= bottom && left <= right) {
            for (int j = left; j <= right; j++) res.push_back(matrix[top][j]);
            top++;
            for (int i = top; i <= bottom; i++) res.push_back(matrix[i][right]);
            right--;
            if (top <= bottom) {
                for (int j = right; j >= left; j--) res.push_back(matrix[bottom][j]);
                bottom--;
            }
            if (left <= right) {
                for (int i = bottom; i >= top; i--) res.push_back(matrix[i][left]);
                left++;
            }
        }
        return res;
    }
};
```

### #73 矩阵置零

**题目**：矩阵中有 0 则整行整列置零，原地

```cpp
class Solution {
public:
    void setZeroes(vector<vector<int>>& matrix) {
        int m = matrix.size(), n = matrix[0].size();
        bool firstRowZero = false, firstColZero = false;
        for (int j = 0; j < n; j++) if (matrix[0][j] == 0) firstRowZero = true;
        for (int i = 0; i < m; i++) if (matrix[i][0] == 0) firstColZero = true;
        
        for (int i = 1; i < m; i++)
            for (int j = 1; j < n; j++)
                if (matrix[i][j] == 0)
                    matrix[i][0] = 0, matrix[0][j] = 0;
        
        for (int i = 1; i < m; i++)
            for (int j = 1; j < n; j++)
                if (matrix[i][0] == 0 || matrix[0][j] == 0)
                    matrix[i][j] = 0;
        
        if (firstRowZero) for (int j = 0; j < n; j++) matrix[0][j] = 0;
        if (firstColZero) for (int i = 0; i < m; i++) matrix[i][0] = 0;
    }
};
```

### #169 多数元素

**题目**：出现次数超过 n/2 的元素

```cpp
class Solution {
public:
    int majorityElement(vector<int>& nums) {
        int candidate = nums[0], count = 1;
        for (int i = 1; i < nums.size(); i++) {
            if (count == 0) {
                candidate = nums[i];
                count = 1;
            } else if (nums[i] == candidate) {
                count++;
            } else {
                count--;
            }
        }
        return candidate;
    }
};
```

### #189 轮转数组

**题目**：将数组向右旋转 k 步

```cpp
class Solution {
public:
    void rotate(vector<int>& nums, int k) {
        int n = nums.size();
        k %= n;
        reverse(nums.begin(), nums.end());
        reverse(nums.begin(), nums.begin() + k);
        reverse(nums.begin() + k, nums.end());
    }
};
```

### #240 搜索二维矩阵 II

**题目**：每行每列均升序，搜索目标值

```cpp
class Solution {
public:
    bool searchMatrix(vector<vector<int>>& matrix, int target) {
        int m = matrix.size(), n = matrix[0].size();
        int i = 0, j = n - 1;
        while (i < m && j >= 0) {
            if (matrix[i][j] == target) return true;
            else if (matrix[i][j] > target) j--;
            else i++;
        }
        return false;
    }
};
```

### #287 寻找重复数

**题目**：n+1 个数的数组，值范围 1\~n，找出重复的数（不修改数组，O(1) 空间）

```cpp
class Solution {
public:
    int findDuplicate(vector<int>& nums) {
        int slow = nums[0], fast = nums[0];
        do {
            slow = nums[slow];
            fast = nums[nums[fast]];
        } while (slow != fast);
        slow = nums[0];
        while (slow != fast) {
            slow = nums[slow];
            fast = nums[fast];
        }
        return slow;
    }
};
```

### #448 找到所有数组中消失的数字

**题目**：1\~n 的数组，有些数字缺失，找出缺失的数字

```cpp
class Solution {
public:
    vector<int> findDisappearedNumbers(vector<int>& nums) {
        for (int num : nums) {
            int idx = abs(num) - 1;
            if (nums[idx] > 0) nums[idx] = -nums[idx];
        }
        vector<int> res;
        for (int i = 0; i < nums.size(); i++) {
            if (nums[i] > 0) res.push_back(i + 1);
        }
        return res;
    }
};
```

### #560 和为 K 的子数组

**题目**：连续子数组和为 k 的个数

```cpp
class Solution {
public:
    int subarraySum(vector<int>& nums, int k) {
        unordered_map<int, int> prefix;
        prefix[0] = 1;
        int curSum = 0, count = 0;
        for (int num : nums) {
            curSum += num;
            count += prefix[curSum - k];
            prefix[curSum]++;
        }
        return count;
    }
};
```

### #581 最短无序连续子数组

**题目**：找出最短的子数组，排序后整个数组升序

```cpp
class Solution {
public:
    int findUnsortedSubarray(vector<int>& nums) {
        int n = nums.size();
        int l = 0, r = -1;
        int maxLeft = nums[0], minRight = nums[n - 1];
        
        for (int i = 0; i < n; i++) {
            if (nums[i] < maxLeft) r = i;
            else maxLeft = nums[i];
            
            if (nums[n - 1 - i] > minRight) l = n - 1 - i;
            else minRight = nums[n - 1 - i];
        }
        
        return r - l + 1;
    }
};
```

---

## 五、栈 / 单调栈（6 题）

### #20 有效的括号

**题目**：判断括号字符串是否有效

```cpp
class Solution {
public:
    bool isValid(string s) {
        unordered_map<char, char> mp = {{')', '('}, {'}', '{'}, {']', '['}};
        stack<char> st;
        for (char c : s) {
            if (mp.count(c)) {
                if (st.empty() || st.top() != mp[c]) return false;
                st.pop();
            } else {
                st.push(c);
            }
        }
        return st.empty();
    }
};
```

### #155 最小栈

**题目**：设计栈，getMin O(1)

```cpp
class MinStack {
private:
    stack<int> st;
    stack<int> min_st;
public:
    MinStack() {
        min_st.push(INT_MAX);
    }
    
    void push(int val) {
        st.push(val);
        min_st.push(min(val, min_st.top()));
    }
    
    void pop() {
        st.pop();
        min_st.pop();
    }
    
    int top() {
        return st.top();
    }
    
    int getMin() {
        return min_st.top();
    }
};
```

### #84 柱状图中最大的矩形

**题目**：柱状图中能勾勒的最大矩形面积

```cpp
class Solution {
public:
    int largestRectangleArea(vector<int>& heights) {
        heights.push_back(0);
        stack<int> st;
        st.push(-1);
        int res = 0;
        for (int i = 0; i < heights.size(); i++) {
            while (st.top() != -1 && heights[st.top()] > heights[i]) {
                int h = heights[st.top()]; st.pop();
                int w = i - st.top() - 1;
                res = max(res, h * w);
            }
            st.push(i);
        }
        return res;
    }
};
```

### #239 滑动窗口最大值

**题目**：每个滑动窗口中的最大值

```cpp
class Solution {
public:
    vector<int> maxSlidingWindow(vector<int>& nums, int k) {
        deque<int> dq;
        vector<int> res;
        for (int i = 0; i < nums.size(); i++) {
            while (!dq.empty() && nums[dq.back()] < nums[i]) dq.pop_back();
            dq.push_back(i);
            if (dq.front() == i - k) dq.pop_front();
            if (i >= k - 1) res.push_back(nums[dq.front()]);
        }
        return res;
    }
};
```

### #394 字符串解码

**题目**：解码 "3\[a2\[c\]\]" → "accaccacc"

```cpp
class Solution {
public:
    string decodeString(string s) {
        stack<pair<string, int>> st;
        string curStr = "";
        int curNum = 0;
        for (char c : s) {
            if (isdigit(c)) curNum = curNum * 10 + (c - '0');
            else if (c == '[') {
                st.push({curStr, curNum});
                curStr = "";
                curNum = 0;
            } else if (c == ']') {
                auto [prevStr, num] = st.top(); st.pop();
                string repeated = "";
                for (int i = 0; i < num; i++) repeated += curStr;
                curStr = prevStr + repeated;
            } else {
                curStr += c;
            }
        }
        return curStr;
    }
};
```

### #739 每日温度

**题目**：下一个更高温度出现在几天后

```cpp
class Solution {
public:
    vector<int> dailyTemperatures(vector<int>& temperatures) {
        int n = temperatures.size();
        vector<int> res(n, 0);
        stack<int> st;
        for (int i = 0; i < n; i++) {
            while (!st.empty() && temperatures[st.top()] < temperatures[i]) {
                int idx = st.top(); st.pop();
                res[idx] = i - idx;
            }
            st.push(i);
        }
        return res;
    }
};
```

---

## 六、二分查找（3 题）

### #4 寻找两个正序数组的中位数

**题目**：两个升序数组，O(log(m+n)) 找中位数

```cpp
class Solution {
public:
    double findMedianSortedArrays(vector<int>& nums1, vector<int>& nums2) {
        if (nums1.size() > nums2.size()) swap(nums1, nums2);
        int m = nums1.size(), n = nums2.size();
        int totalLeft = (m + n + 1) / 2;
        int l = 0, r = m;
        while (l <= r) {
            int i = (l + r) / 2;
            int j = totalLeft - i;
            if (i < m && nums1[i] < nums2[j - 1]) {
                l = i + 1;
            } else if (i > 0 && nums1[i - 1] > nums2[j]) {
                r = i - 1;
            } else {
                int maxLeft = 0;
                if (i == 0) maxLeft = nums2[j - 1];
                else if (j == 0) maxLeft = nums1[i - 1];
                else maxLeft = max(nums1[i - 1], nums2[j - 1]);
                
                if ((m + n) % 2 == 1) return maxLeft;
                
                int minRight = 0;
                if (i == m) minRight = nums2[j];
                else if (j == n) minRight = nums1[i];
                else minRight = min(nums1[i], nums2[j]);
                
                return (maxLeft + minRight) / 2.0;
            }
        }
        return 0.0;
    }
};
```

### #33 搜索旋转排序数组

**题目**：旋转后的升序数组，搜索目标值

```cpp
class Solution {
public:
    int search(vector<int>& nums, int target) {
        int l = 0, r = nums.size() - 1;
        while (l <= r) {
            int mid = l + (r - l) / 2;
            if (nums[mid] == target) return mid;
            if (nums[l] <= nums[mid]) {
                if (nums[l] <= target && target < nums[mid]) r = mid - 1;
                else l = mid + 1;
            } else {
                if (nums[mid] < target && target <= nums[r]) l = mid + 1;
                else r = mid - 1;
            }
        }
        return -1;
    }
};
```

### #34 在排序数组中查找元素的第一个和最后一个位置

**题目**：找 target 的起始和结束位置

```cpp
class Solution {
public:
    vector<int> searchRange(vector<int>& nums, int target) {
        auto left = lower_bound(nums.begin(), nums.end(), target);
        if (left == nums.end() || *left != target) return {-1, -1};
        auto right = upper_bound(nums.begin(), nums.end(), target) - 1;
        return {(int)(left - nums.begin()), (int)(right - nums.begin())};
    }
};
```

---

## 七、链表（9 题）

### #21 合并两个有序链表

**题目**：合并两个升序链表

```cpp
class Solution {
public:
    ListNode* mergeTwoLists(ListNode* list1, ListNode* list2) {
        ListNode* dummy = new ListNode();
        ListNode* cur = dummy;
        while (list1 && list2) {
            if (list1->val < list2->val) {
                cur->next = list1;
                list1 = list1->next;
            } else {
                cur->next = list2;
                list2 = list2->next;
            }
            cur = cur->next;
        }
        cur->next = list1 ? list1 : list2;
        return dummy->next;
    }
};
```

### #141 环形链表

**题目**：判断链表是否有环

```cpp
class Solution {
public:
    bool hasCycle(ListNode *head) {
        ListNode *slow = head, *fast = head;
        while (fast && fast->next) {
            slow = slow->next;
            fast = fast->next->next;
            if (slow == fast) return true;
        }
        return false;
    }
};
```

### #142 环形链表 II

**题目**：找到环的入口节点

```cpp
class Solution {
public:
    ListNode *detectCycle(ListNode *head) {
        ListNode *slow = head, *fast = head;
        while (fast && fast->next) {
            slow = slow->next;
            fast = fast->next->next;
            if (slow == fast) {
                slow = head;
                while (slow != fast) {
                    slow = slow->next;
                    fast = fast->next;
                }
                return slow;
            }
        }
        return nullptr;
    }
};
```

### #160 相交链表

**题目**：找到两个链表的相交节点

```cpp
class Solution {
public:
    ListNode *getIntersectionNode(ListNode *headA, ListNode *headB) {
        ListNode *a = headA, *b = headB;
        while (a != b) {
            a = a ? a->next : headB;
            b = b ? b->next : headA;
        }
        return a;
    }
};
```

### #206 反转链表

**题目**：反转单链表

```cpp
class Solution {
public:
    ListNode* reverseList(ListNode* head) {
        ListNode *pre = nullptr, *cur = head;
        while (cur) {
            ListNode* nxt = cur->next;
            cur->next = pre;
            pre = cur;
            cur = nxt;
        }
        return pre;
    }
};
```

### #19 删除链表的倒数第 N 个节点

**题目**：删除倒数第 n 个节点

```cpp
class Solution {
public:
    ListNode* removeNthFromEnd(ListNode* head, int n) {
        ListNode* dummy = new ListNode(0, head);
        ListNode* fast = dummy;
        ListNode* slow = dummy;
        for (int i = 0; i < n; i++) fast = fast->next;
        while (fast->next) {
            fast = fast->next;
            slow = slow->next;
        }
        slow->next = slow->next->next;
        return dummy->next;
    }
};
```

### #2 两数相加

**题目**：两个链表表示的数字相加

```cpp
class Solution {
public:
    ListNode* addTwoNumbers(ListNode* l1, ListNode* l2) {
        ListNode* dummy = new ListNode();
        ListNode* cur = dummy;
        int carry = 0;
        while (l1 || l2 || carry) {
            int v1 = l1 ? l1->val : 0;
            int v2 = l2 ? l2->val : 0;
            int total = v1 + v2 + carry;
            carry = total / 10;
            cur->next = new ListNode(total % 10);
            cur = cur->next;
            if (l1) l1 = l1->next;
            if (l2) l2 = l2->next;
        }
        return dummy->next;
    }
};
```

### #148 排序链表

**题目**：对链表进行排序（O(n log n) 时间，O(1) 空间）

```cpp
class Solution {
public:
    ListNode* sortList(ListNode* head) {
        if (!head || !head->next) return head;
        
        ListNode *slow = head, *fast = head->next;
        while (fast && fast->next) {
            slow = slow->next;
            fast = fast->next->next;
        }
        ListNode* mid = slow->next;
        slow->next = nullptr;
        
        ListNode* left = sortList(head);
        ListNode* right = sortList(mid);
        
        ListNode* dummy = new ListNode();
        ListNode* cur = dummy;
        while (left && right) {
            if (left->val < right->val) {
                cur->next = left;
                left = left->next;
            } else {
                cur->next = right;
                right = right->next;
            }
            cur = cur->next;
        }
        cur->next = left ? left : right;
        return dummy->next;
    }
};
```

### #234 回文链表

**题目**：判断链表是否为回文

```cpp
class Solution {
public:
    bool isPalindrome(ListNode* head) {
        ListNode *slow = head, *fast = head;
        while (fast && fast->next) {
            slow = slow->next;
            fast = fast->next->next;
        }
        
        ListNode *prev = nullptr;
        while (slow) {
            ListNode* nxt = slow->next;
            slow->next = prev;
            prev = slow;
            slow = nxt;
        }
        
        ListNode *left = head, *right = prev;
        while (right) {
            if (left->val != right->val) return false;
            left = left->next;
            right = right->next;
        }
        return true;
    }
};
```

---

## 八、二叉树（18 题）

### #94 二叉树的中序遍历

**题目**：返回中序遍历结果

```cpp
class Solution {
public:
    vector<int> inorderTraversal(TreeNode* root) {
        vector<int> res;
        function<void(TreeNode*)> dfs = [&](TreeNode* node) {
            if (!node) return;
            dfs(node->left);
            res.push_back(node->val);
            dfs(node->right);
        };
        dfs(root);
        return res;
    }
};
```

### #98 验证二叉搜索树

**题目**：判断是否为 BST

```cpp
class Solution {
public:
    bool isValidBST(TreeNode* root) {
        function<bool(TreeNode*, long, long)> dfs = [&](TreeNode* node, long low, long high) {
            if (!node) return true;
            if (node->val <= low || node->val >= high) return false;
            return dfs(node->left, low, node->val) && dfs(node->right, node->val, high);
        };
        return dfs(root, LONG_MIN, LONG_MAX);
    }
};
```

### #101 对称二叉树

**题目**：判断二叉树是否轴对称

```cpp
class Solution {
public:
    bool isSymmetric(TreeNode* root) {
        function<bool(TreeNode*, TreeNode*)> check = [&](TreeNode* p, TreeNode* q) {
            if (!p && !q) return true;
            if (!p || !q) return false;
            return p->val == q->val && check(p->left, q->right) && check(p->right, q->left);
        };
        return check(root->left, root->right);
    }
};
```

### #102 二叉树的层序遍历

**题目**：按层返回二叉树节点值

```cpp
class Solution {
public:
    vector<vector<int>> levelOrder(TreeNode* root) {
        if (!root) return {};
        queue<TreeNode*> q;
        q.push(root);
        vector<vector<int>> res;
        while (!q.empty()) {
            int sz = q.size();
            vector<int> level;
            for (int i = 0; i < sz; i++) {
                TreeNode* node = q.front(); q.pop();
                level.push_back(node->val);
                if (node->left) q.push(node->left);
                if (node->right) q.push(node->right);
            }
            res.push_back(level);
        }
        return res;
    }
};
```

### #104 二叉树的最大深度

**题目**：求二叉树最大深度

```cpp
class Solution {
public:
    int maxDepth(TreeNode* root) {
        if (!root) return 0;
        return 1 + max(maxDepth(root->left), maxDepth(root->right));
    }
};
```

### #105 从前序与中序遍历构造二叉树

**题目**：根据前序和中序遍历重建二叉树

```cpp
class Solution {
public:
    TreeNode* buildTree(vector<int>& preorder, vector<int>& inorder) {
        if (preorder.empty()) return nullptr;
        int rootVal = preorder[0];
        TreeNode* root = new TreeNode(rootVal);
        int idx = find(inorder.begin(), inorder.end(), rootVal) - inorder.begin();
        vector<int> leftPre(preorder.begin()+1, preorder.begin()+idx+1);
        vector<int> rightPre(preorder.begin()+idx+1, preorder.end());
        vector<int> leftIn(inorder.begin(), inorder.begin()+idx);
        vector<int> rightIn(inorder.begin()+idx+1, inorder.end());
        root->left = buildTree(leftPre, leftIn);
        root->right = buildTree(rightPre, rightIn);
        return root;
    }
};
```

### #108 将有序数组转换为二叉搜索树

**题目**：将升序数组转为高度平衡 BST

```cpp
class Solution {
public:
    TreeNode* sortedArrayToBST(vector<int>& nums) {
        function<TreeNode*(int, int)> build = [&](int l, int r) -> TreeNode* {
            if (l > r) return nullptr;
            int mid = l + (r - l) / 2;
            TreeNode* root = new TreeNode(nums[mid]);
            root->left = build(l, mid - 1);
            root->right = build(mid + 1, r);
            return root;
        };
        return build(0, nums.size() - 1);
    }
};
```

### #110 平衡二叉树

**题目**：判断二叉树是否高度平衡

```cpp
class Solution {
public:
    bool isBalanced(TreeNode* root) {
        function<pair<int,bool>(TreeNode*)> dfs = [&](TreeNode* node) -> pair<int,bool> {
            if (!node) return {0, true};
            auto [lh, lb] = dfs(node->left);
            auto [rh, rb] = dfs(node->right);
            bool balanced = lb && rb && abs(lh - rh) <= 1;
            return {1 + max(lh, rh), balanced};
        };
        return dfs(root).second;
    }
};
```

### #112 路径总和

**题目**：是否存在根到叶子路径和等于 target

```cpp
class Solution {
public:
    bool hasPathSum(TreeNode* root, int targetSum) {
        if (!root) return false;
        if (!root->left && !root->right) return root->val == targetSum;
        return hasPathSum(root->left, targetSum - root->val) || hasPathSum(root->right, targetSum - root->val);
    }
};
```

### #226 翻转二叉树

**题目**：翻转二叉树（镜像）

```cpp
class Solution {
public:
    TreeNode* invertTree(TreeNode* root) {
        if (!root) return nullptr;
        swap(root->left, root->right);
        invertTree(root->left);
        invertTree(root->right);
        return root;
    }
};
```

### #236 二叉树的最近公共祖先

**题目**：找两个节点的最近公共祖先

```cpp
class Solution {
public:
    TreeNode* lowestCommonAncestor(TreeNode* root, TreeNode* p, TreeNode* q) {
        if (!root || root == p || root == q) return root;
        TreeNode* left = lowestCommonAncestor(root->left, p, q);
        TreeNode* right = lowestCommonAncestor(root->right, p, q);
        if (left && right) return root;
        return left ? left : right;
    }
};
```

### #124 二叉树中的最大路径和

**题目**：任意节点到任意节点的最大路径和（可经过根）

```cpp
class Solution {
public:
    int maxPathSum(TreeNode* root) {
        int res = INT_MIN;
        function<int(TreeNode*)> dfs = [&](TreeNode* node) -> int {
            if (!node) return 0;
            int left = max(dfs(node->left), 0);
            int right = max(dfs(node->right), 0);
            res = max(res, left + right + node->val);
            return node->val + max(left, right);
        };
        dfs(root);
        return res;
    }
};
```

### #337 打家劫舍 III

**题目**：二叉树结构，不能偷相连的节点

```cpp
class Solution {
public:
    int rob(TreeNode* root) {
        function<pair<int,int>(TreeNode*)> dfs = [&](TreeNode* node) -> pair<int,int> {
            if (!node) return {0, 0};
            auto [lRob, lSkip] = dfs(node->left);
            auto [rRob, rSkip] = dfs(node->right);
            int robThis = node->val + lSkip + rSkip;
            int skipThis = max(lRob, lSkip) + max(rRob, rSkip);
            return {robThis, skipThis};
        };
        auto [robRoot, skipRoot] = dfs(root);
        return max(robRoot, skipRoot);
    }
};
```

### #437 路径总和 III

**题目**：二叉树中路径和等于 target 的路径数（路径不一定从根开始）

```cpp
class Solution {
public:
    int pathSum(TreeNode* root, int targetSum) {
        unordered_map<long, int> prefix;
        prefix[0] = 1;
        
        function<int(TreeNode*, long)> dfs = [&](TreeNode* node, long curSum) -> int {
            if (!node) return 0;
            curSum += node->val;
            int count = prefix[curSum - targetSum];
            prefix[curSum]++;
            count += dfs(node->left, curSum);
            count += dfs(node->right, curSum);
            prefix[curSum]--;
            return count;
        };
        
        return dfs(root, 0);
    }
};
```

### #538 把二叉搜索树转换为累加树

**题目**：每个节点的值改为原树中大于等于该节点值的和

```cpp
class Solution {
public:
    TreeNode* convertBST(TreeNode* root) {
        int total = 0;
        function<void(TreeNode*)> dfs = [&](TreeNode* node) {
            if (!node) return;
            dfs(node->right);
            total += node->val;
            node->val = total;
            dfs(node->left);
        };
        dfs(root);
        return root;
    }
};
```

### #543 二叉树的直径

**题目**：任意两节点间最长路径长度

```cpp
class Solution {
public:
    int diameterOfBinaryTree(TreeNode* root) {
        int res = 0;
        function<int(TreeNode*)> dfs = [&](TreeNode* node) -> int {
            if (!node) return 0;
            int left = dfs(node->left);
            int right = dfs(node->right);
            res = max(res, left + right);
            return 1 + max(left, right);
        };
        dfs(root);
        return res;
    }
};
```

### #617 合并二叉树

**题目**：合并两棵二叉树，重叠节点值相加

```cpp
class Solution {
public:
    TreeNode* mergeTrees(TreeNode* root1, TreeNode* root2) {
        if (!root1) return root2;
        if (!root2) return root1;
        TreeNode* root = new TreeNode(root1->val + root2->val);
        root->left = mergeTrees(root1->left, root2->left);
        root->right = mergeTrees(root1->right, root2->right);
        return root;
    }
};
```

### #297 二叉树的序列化与反序列化

**题目**：设计算法序列化/反序列化二叉树

```cpp
class Codec {
public:
    string serialize(TreeNode* root) {
        if (!root) return "#";
        return to_string(root->val) + "," + serialize(root->left) + "," + serialize(root->right);
    }
    
    TreeNode* deserialize(string data) {
        queue<string> q;
        stringstream ss(data);
        string token;
        while (getline(ss, token, ',')) q.push(token);
        return dfs(q);
    }
    
    TreeNode* dfs(queue<string>& q) {
        string val = q.front(); q.pop();
        if (val == "#") return nullptr;
        TreeNode* node = new TreeNode(stoi(val));
        node->left = dfs(q);
        node->right = dfs(q);
        return node;
    }
};
```

---

## 九、回溯（5 题）

### #17 电话号码的字母组合

**题目**：数字映射字母，返回所有组合

```cpp
class Solution {
public:
    vector<string> letterCombinations(string digits) {
        if (digits.empty()) return {};
        vector<string> mapping = {"", "", "abc", "def", "ghi", "jkl", "mno", "pqrs", "tuv", "wxyz"};
        vector<string> res;
        function<void(int, string)> backtrack = [&](int idx, string path) {
            if (idx == digits.size()) {
                res.push_back(path);
                return;
            }
            for (char ch : mapping[digits[idx] - '0']) {
                backtrack(idx + 1, path + ch);
            }
        };
        backtrack(0, "");
        return res;
    }
};
```

### #22 括号生成

**题目**：生成 n 对括号的所有合法组合

```cpp
class Solution {
public:
    vector<string> generateParenthesis(int n) {
        vector<string> res;
        function<void(int, int, string)> backtrack = [&](int open, int close, string path) {
            if (open == n && close == n) {
                res.push_back(path);
                return;
            }
            if (open < n) backtrack(open + 1, close, path + '(');
            if (close < open) backtrack(open, close + 1, path + ')');
        };
        backtrack(0, 0, "");
        return res;
    }
};
```

### #39 组合总和

**题目**：候选数字可重复使用，找出所有和为 target 的组合

```cpp
class Solution {
public:
    vector<vector<int>> combinationSum(vector<int>& candidates, int target) {
        vector<vector<int>> res;
        vector<int> path;
        function<void(int, int)> backtrack = [&](int start, int remaining) {
            if (remaining == 0) {
                res.push_back(path);
                return;
            }
            for (int i = start; i < candidates.size(); i++) {
                if (candidates[i] > remaining) continue;
                path.push_back(candidates[i]);
                backtrack(i, remaining - candidates[i]);
                path.pop_back();
            }
        };
        backtrack(0, target);
        return res;
    }
};
```

### #46 全排列

**题目**：返回所有排列

```cpp
class Solution {
public:
    vector<vector<int>> permute(vector<int>& nums) {
        vector<vector<int>> res;
        vector<int> path;
        vector<bool> used(nums.size(), false);
        function<void()> backtrack = [&]() {
            if (path.size() == nums.size()) {
                res.push_back(path);
                return;
            }
            for (int i = 0; i < nums.size(); i++) {
                if (used[i]) continue;
                used[i] = true;
                path.push_back(nums[i]);
                backtrack();
                path.pop_back();
                used[i] = false;
            }
        };
        backtrack();
        return res;
    }
};
```

### #78 子集

**题目**：返回所有子集

```cpp
class Solution {
public:
    vector<vector<int>> subsets(vector<int>& nums) {
        vector<vector<int>> res;
        vector<int> path;
        function<void(int)> backtrack = [&](int start) {
            res.push_back(path);
            for (int i = start; i < nums.size(); i++) {
                path.push_back(nums[i]);
                backtrack(i + 1);
                path.pop_back();
            }
        };
        backtrack(0);
        return res;
    }
};
```

---

## 十、堆（3 题）

### #23 合并 K 个升序链表

**题目**：合并 k 个升序链表

```cpp
class Solution {
public:
    ListNode* mergeKLists(vector<ListNode*>& lists) {
        auto cmp = [](ListNode* a, ListNode* b) { return a->
```

**用户:**

继续

**元宝:**

```cpp
        auto cmp = [](ListNode* a, ListNode* b) { return a->val > b->val; };
        priority_queue<ListNode*, vector<ListNode*>, decltype(cmp)> pq(cmp);
        for (ListNode* list : lists) {
            if (list) pq.push(list);
        }
        ListNode* dummy = new ListNode();
        ListNode* cur = dummy;
        while (!pq.empty()) {
            ListNode* node = pq.top(); pq.pop();
            cur->next = node;
            cur = cur->next;
            if (node->next) pq.push(node->next);
        }
        return dummy->next;
    }
};
```

### #215 数组中的第 K 个最大元素

**题目**：无序数组找第 k 大的元素

```cpp
class Solution {
public:
    int findKthLargest(vector<int>& nums, int k) {
        priority_queue<int, vector<int>, greater<int>> pq(nums.begin(), nums.begin() + k);
        for (int i = k; i < nums.size(); i++) {
            if (nums[i] > pq.top()) {
                pq.pop();
                pq.push(nums[i]);
            }
        }
        return pq.top();
    }
};
```

### #347 前 K 个高频元素

**题目**：返回出现频率最高的 k 个元素

```cpp
class Solution {
public:
    vector<int> topKFrequent(vector<int>& nums, int k) {
        unordered_map<int, int> freq;
        for (int num : nums) freq[num]++;
        priority_queue<pair<int,int>> pq;
        for (auto& [num, cnt] : freq) pq.push({cnt, num});
        vector<int> res;
        for (int i = 0; i < k; i++) {
            res.push_back(pq.top().second);
            pq.pop();
        }
        return res;
    }
};
```

---

## 十一、贪心（3 题）

### #55 跳跃游戏

**题目**：能否跳到最后一个位置

```cpp
class Solution {
public:
    bool canJump(vector<int>& nums) {
        int farthest = 0;
        for (int i = 0; i < nums.size(); i++) {
            if (i > farthest) return false;
            farthest = max(farthest, i + nums[i]);
        }
        return true;
    }
};
```

### #45 跳跃游戏 II

**题目**：最少跳几次到达最后

```cpp
class Solution {
public:
    int jump(vector<int>& nums) {
        int jumps = 0, curEnd = 0, farthest = 0;
        for (int i = 0; i < nums.size() - 1; i++) {
            farthest = max(farthest, i + nums[i]);
            if (i == curEnd) {
                jumps++;
                curEnd = farthest;
            }
        }
        return jumps;
    }
};
```

### #134 加油站

**题目**：环形加油站，找能跑完一圈的起点

```cpp
class Solution {
public:
    int canCompleteCircuit(vector<int>& gas, vector<int>& cost) {
        int totalGas = 0, totalCost = 0, tank = 0, start = 0;
        for (int i = 0; i < gas.size(); i++) {
            totalGas += gas[i];
            totalCost += cost[i];
            tank += gas[i] - cost[i];
            if (tank < 0) {
                start = i + 1;
                tank = 0;
            }
        }
        return totalGas >= totalCost ? start : -1;
    }
};
```

---

## 十二、动态规划（19 题）

### #70 爬楼梯

**题目**：爬 n 阶楼梯，每次 1 或 2 步，有多少种方法

```cpp
class Solution {
public:
    int climbStairs(int n) {
        if (n <= 2) return n;
        int a = 1, b = 2;
        for (int i = 3; i <= n; i++) {
            int tmp = a + b;
            a = b;
            b = tmp;
        }
        return b;
    }
};
```

### #62 不同路径

**题目**：m×n 网格，从左上到右下，只能向右向下，多少条路

```cpp
class Solution {
public:
    int uniquePaths(int m, int n) {
        vector<int> dp(n, 1);
        for (int i = 1; i < m; i++) {
            for (int j = 1; j < n; j++) {
                dp[j] += dp[j - 1];
            }
        }
        return dp[n - 1];
    }
};
```

### #64 最小路径和

**题目**：m×n 网格，找左上到右下最小路径和

```cpp
class Solution {
public:
    int minPathSum(vector<vector<int>>& grid) {
        int m = grid.size(), n = grid[0].size();
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                if (i == 0 && j == 0) continue;
                else if (i == 0) grid[i][j] += grid[i][j-1];
                else if (j == 0) grid[i][j] += grid[i-1][j];
                else grid[i][j] += min(grid[i-1][j], grid[i][j-1]);
            }
        }
        return grid[m-1][n-1];
    }
};
```

### #300 最长递增子序列

**题目**：找出最长严格递增子序列的长度

```cpp
class Solution {
public:
    int lengthOfLIS(vector<int>& nums) {
        vector<int> tails;
        for (int num : nums) {
            auto it = lower_bound(tails.begin(), tails.end(), num);
            if (it == tails.end()) tails.push_back(num);
            else *it = num;
        }
        return tails.size();
    }
};
```

### #198 打家劫舍

**题目**：不能偷相邻房屋，求最大金额

```cpp
class Solution {
public:
    int rob(vector<int>& nums) {
        int prev = 0, curr = 0;
        for (int num : nums) {
            int tmp = curr;
            curr = max(curr, prev + num);
            prev = tmp;
        }
        return curr;
    }
};
```

### #213 打家劫舍 II

**题目**：房屋围成一圈，不能偷相邻

```cpp
class Solution {
public:
    int rob(vector<int>& nums) {
        if (nums.size() == 1) return nums[0];
        auto robLine = [&](int l, int r) {
            int prev = 0, curr = 0;
            for (int i = l; i <= r; i++) {
                int tmp = curr;
                curr = max(curr, prev + nums[i]);
                prev = tmp;
            }
            return curr;
        };
        return max(robLine(0, nums.size()-2), robLine(1, nums.size()-1));
    }
};
```

### #322 零钱兑换

**题目**：凑成 amount 所需的最少硬币数

```cpp
class Solution {
public:
    int coinChange(vector<int>& coins, int amount) {
        vector<int> dp(amount + 1, INT_MAX);
        dp[0] = 0;
        for (int i = 1; i <= amount; i++) {
            for (int coin : coins) {
                if (i >= coin && dp[i - coin] != INT_MAX) {
                    dp[i] = min(dp[i], dp[i - coin] + 1);
                }
            }
        }
        return dp[amount] == INT_MAX ? -1 : dp[amount];
    }
};
```

### #416 分割等和子集

**题目**：能否将数组分成两个和相等的子集

```cpp
class Solution {
public:
    bool canPartition(vector<int>& nums) {
        int total = accumulate(nums.begin(), nums.end(), 0);
        if (total % 2) return false;
        int target = total / 2;
        vector<bool> dp(target + 1, false);
        dp[0] = true;
        for (int num : nums) {
            for (int i = target; i >= num; i--) {
                if (dp[i - num]) dp[i] = true;
            }
        }
        return dp[target];
    }
};
```

### #121 买卖股票的最佳时机

**题目**：一次交易的最大利润

```cpp
class Solution {
public:
    int maxProfit(vector<int>& prices) {
        int minPrice = INT_MAX;
        int maxProfit = 0;
        for (int price : prices) {
            if (price < minPrice) minPrice = price;
            else if (price - minPrice > maxProfit) maxProfit = price - minPrice;
        }
        return maxProfit;
    }
};
```

### #139 单词拆分

**题目**：字符串能否由字典中的单词拼接而成

```cpp
class Solution {
public:
    bool wordBreak(string s, vector<string>& wordDict) {
        unordered_set<string> wordSet(wordDict.begin(), wordDict.end());
        vector<bool> dp(s.size() + 1, false);
        dp[0] = true;
        for (int i = 1; i <= s.size(); i++) {
            for (int j = 0; j < i; j++) {
                if (dp[j] && wordSet.count(s.substr(j, i - j))) {
                    dp[i] = true;
                    break;
                }
            }
        }
        return dp[s.size()];
    }
};
```

### #152 乘积最大子数组

**题目**：乘积最大的连续子数组

```cpp
class Solution {
public:
    int maxProduct(vector<int>& nums) {
        int res = nums[0], maxSoFar = nums[0], minSoFar = nums[0];
        for (int i = 1; i < nums.size(); i++) {
            int candidates[] = {nums[i], maxSoFar * nums[i], minSoFar * nums[i]};
            maxSoFar = max({candidates[0], candidates[1], candidates[2]});
            minSoFar = min({candidates[0], candidates[1], candidates[2]});
            res = max(res, maxSoFar);
        }
        return res;
    }
};
```

### #279 完全平方数

**题目**：和为 n 的最少完全平方数个数

```cpp
class Solution {
public:
    int numSquares(int n) {
        vector<int> dp(n + 1, INT_MAX);
        dp[0] = 0;
        for (int i = 1; i <= n; i++) {
            for (int j = 1; j * j <= i; j++) {
                dp[i] = min(dp[i], dp[i - j * j] + 1);
            }
        }
        return dp[n];
    }
};
```

### #309 最佳买卖股票时机含冷冻期

**题目**：可以多次交易，卖出后第二天不能买入

```cpp
class Solution {
public:
    int maxProfit(vector<int>& prices) {
        int hold = -prices[0], sold = 0, rest = 0;
        for (int i = 1; i < prices.size(); i++) {
            int prevSold = sold;
            sold = hold + prices[i];
            hold = max(hold, rest - prices[i]);
            rest = max(rest, prevSold);
        }
        return max(sold, rest);
    }
};
```

### #338 比特位计数

**题目**：0 到 n 每个数的二进制中 1 的个数

```cpp
class Solution {
public:
    vector<int> countBits(int n) {
        vector<int> dp(n + 1, 0);
        for (int i = 1; i <= n; i++) {
            dp[i] = dp[i >> 1] + (i & 1);
        }
        return dp;
    }
};
```

### #494 目标和

**题目**：用 +/- 连接数组，使表达式结果等于 target，求方案数

```cpp
class Solution {
public:
    int findTargetSumWays(vector<int>& nums, int target) {
        int total = accumulate(nums.begin(), nums.end(), 0);
        if (abs(target) > total || (total + target) % 2) return 0;
        
        int pos = (total + target) / 2;
        vector<int> dp(pos + 1, 0);
        dp[0] = 1;
        for (int num : nums) {
            for (int i = pos; i >= num; i--) {
                dp[i] += dp[i - num];
            }
        }
        return dp[pos];
    }
};
```

### #647 回文子串

**题目**：字符串中回文子串的个数

```cpp
class Solution {
public:
    int countSubstrings(string s) {
        int n = s.size(), count = 0;
        for (int center = 0; center < 2 * n - 1; center++) {
            int left = center / 2;
            int right = left + center % 2;
            while (left >= 0 && right < n && s[left] == s[right]) {
                count++;
                left--;
                right++;
            }
        }
        return count;
    }
};
```

### #1143 最长公共子序列

**题目**：两个字符串的最长公共子序列长度

```cpp
class Solution {
public:
    int longestCommonSubsequence(string text1, string text2) {
        int m = text1.size(), n = text2.size();
        vector<vector<int>> dp(m + 1, vector<int>(n + 1, 0));
        for (int i = 1; i <= m; i++) {
            for (int j = 1; j <= n; j++) {
                if (text1[i-1] == text2[j-1])
                    dp[i][j] = dp[i-1][j-1] + 1;
                else
                    dp[i][j] = max(dp[i-1][j], dp[i][j-1]);
            }
        }
        return dp[m][n];
    }
};
```

### #5 最长回文子串

**题目**：找出字符串中最长的回文子串

```cpp
class Solution {
public:
    string longestPalindrome(string s) {
        int n = s.size();
        if (n < 2) return s;
        int start = 0, maxLen = 1;
        vector<vector<bool>> dp(n, vector<bool>(n, false));
        for (int i = 0; i < n; i++) dp[i][i] = true;
        
        for (int len = 2; len <= n; len++) {
            for (int i = 0; i + len - 1 < n; i++) {
                int j = i + len - 1;
                if (s[i] == s[j]) {
                    if (len == 2 || dp[i + 1][j - 1]) {
                        dp[i][j] = true;
                        if (len > maxLen) {
                            start = i;
                            maxLen = len;
                        }
                    }
                }
            }
        }
        return s.substr(start, maxLen);
    }
};
```

### #221 最大正方形

**题目**：二维 0-1 矩阵中，找到只含 1 的最大正方形面积

```cpp
class Solution {
public:
    int maximalSquare(vector<vector<char>>& matrix) {
        int m = matrix.size(), n = matrix[0].size();
        vector<vector<int>> dp(m, vector<int>(n, 0));
        int maxSide = 0;
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                if (matrix[i][j] == '1') {
                    if (i == 0 || j == 0) dp[i][j] = 1;
                    else dp[i][j] = min({dp[i-1][j], dp[i][j-1], dp[i-1][j-1]}) + 1;
                    maxSide = max(maxSide, dp[i][j]);
                }
            }
        }
        return maxSide * maxSide;
    }
};
```

---

## 十三、图 / BFS-DFS（4 题）

### #200 岛屿数量

**题目**：二维网格中 '1' 代表陆地，求岛屿数量

```cpp
class Solution {
public:
    int numIslands(vector<vector<char>>& grid) {
        int m = grid.size(), n = grid[0].size();
        int count = 0;
        function<void(int,int)> dfs = [&](int i, int j) {
            if (i < 0 || i >= m || j < 0 || j >= n || grid[i][j] == '0') return;
            grid[i][j] = '0';
            dfs(i+1, j); dfs(i-1, j); dfs(i, j+1); dfs(i, j-1);
        };
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                if (grid[i][j] == '1') {
                    count++;
                    dfs(i, j);
                }
            }
        }
        return count;
    }
};
```

### #207 课程表

**题目**：课程有先修关系，判断是否能完成所有课程

```cpp
class Solution {
public:
    bool canFinish(int numCourses, vector<vector<int>>& prerequisites) {
        vector<int> indegree(numCourses, 0);
        vector<vector<int>> graph(numCourses);
        for (auto& p : prerequisites) {
            graph[p[1]].push_back(p[0]);
            indegree[p[0]]++;
        }
        queue<int> q;
        for (int i = 0; i < numCourses; i++) {
            if (indegree[i] == 0) q.push(i);
        }
        int count = 0;
        while (!q.empty()) {
            int node = q.front(); q.pop();
            count++;
            for (int neighbor : graph[node]) {
                if (--indegree[neighbor] == 0) q.push(neighbor);
            }
        }
        return count == numCourses;
    }
};
```

### #994 腐烂的橘子

**题目**：每分钟新鲜橘子被相邻腐烂橘子感染，求全部腐烂所需分钟

```cpp
class Solution {
public:
    int orangesRotting(vector<vector<int>>& grid) {
        int m = grid.size(), n = grid[0].size();
        queue<tuple<int,int,int>> q;
        int fresh = 0;
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                if (grid[i][j] == 2) q.push({i, j, 0});
                else if (grid[i][j] == 1) fresh++;
            }
        }
        int minutes = 0;
        vector<pair<int,int>> dirs = {{1,0},{-1,0},{0,1},{0,-1}};
        while (!q.empty()) {
            auto [i, j, time] = q.front(); q.pop();
            minutes = max(minutes, time);
            for (auto [di, dj] : dirs) {
                int ni = i + di, nj = j + dj;
                if (ni >= 0 && ni < m && nj >= 0 && nj < n && grid[ni][nj] == 1) {
                    grid[ni][nj] = 2;
                    fresh--;
                    q.push({ni, nj, time + 1});
                }
            }
        }
        return fresh > 0 ? -1 : minutes;
    }
};
```

### #399 除法求值

**题目**：已知 a/b = 2.0, b/c = 3.0，求 a/c 等查询结果

```cpp
class Solution {
public:
    vector<double> calcEquation(vector<vector<string>>& equations, vector<double>& values, vector<vector<string>>& queries) {
        unordered_map<string, vector<pair<string, double>>> graph;
        for (int i = 0; i < equations.size(); i++) {
            string a = equations[i][0], b = equations[i][1];
            double val = values[i];
            graph[a].push_back({b, val});
            graph[b].push_back({a, 1.0 / val});
        }
        
        vector<double> res;
        for (auto& q : queries) {
            string start = q[0], end = q[1];
            if (!graph.count(start) || !graph.count(end)) {
                res.push_back(-1.0);
                continue;
            }
            unordered_set<string> visited;
            function<double(string, string)> dfs = [&](string cur, string target) -> double {
                if (cur == target) return 1.0;
                visited.insert(cur);
                for (auto& [neighbor, val] : graph[cur]) {
                    if (!visited.count(neighbor)) {
                        double result = dfs(neighbor, target);
                        if (result != -1.0) return val * result;
                    }
                }
                return -1.0;
            };
            res.push_back(dfs(start, end));
        }
        return res;
    }
};
```

---

## 十四、设计 / 数据结构（2 题）

### #146 LRU 缓存

**题目**：实现 LRU 缓存，get 和 put 都是 O(1)

```cpp
struct Node {
    int key, val;
    Node *prev, *next;
    Node(int k, int v) : key(k), val(v), prev(nullptr), next(nullptr) {}
};

class LRUCache {
private:
    int cap;
    unordered_map<int, Node*> mp;
    Node *head, *tail;
    
    void remove(Node* node) {
        node->prev->next = node->next;
        node->next->prev = node->prev;
    }
    
    void addToHead(Node* node) {
        node->next = head->next;
        node->prev = head;
        head->next->prev = node;
        head->next = node;
    }
    
public:
    LRUCache(int capacity) : cap(capacity) {
        head = new Node(-1, -1);
        tail = new Node(-1, -1);
        head->next = tail;
        tail->prev = head;
    }
    
    int get(int key) {
        if (mp.count(key)) {
            Node* node = mp[key];
            remove(node);
            addToHead(node);
            return node->val;
        }
        return -1;
    }
    
    void put(int key, int value) {
        if (mp.count(key)) {
            Node* node = mp[key];
            node->val = value;
            remove(node);
            addToHead(node);
        } else {
            if (mp.size() == cap) {
                Node* lru = tail->prev;
                remove(lru);
                mp.erase(lru->key);
                delete lru;
            }
            Node* node = new Node(key, value);
            mp[key] = node;
            addToHead(node);
        }
    }
};
```

### #208 实现 Trie（前缀树）

**题目**：实现 Trie 的 insert、search、startsWith

```cpp
class Trie {
private:
    vector<Trie*> children;
    bool isEnd;
public:
    Trie() : children(26, nullptr), isEnd(false) {}
    
    void insert(string word) {
        Trie* node = this;
        for (char c : word) {
            int idx = c - 'a';
            if (!node->children[idx]) node->children[idx] = new Trie();
            node = node->children[idx];
        }
        node->isEnd = true;
    }
    
    bool search(string word) {
        Trie* node = this;
        for (char c : word) {
            int idx = c - 'a';
            if (!node->children[idx]) return false;
            node = node->children[idx];
        }
        return node->isEnd;
    }
    
    bool startsWith(string prefix) {
        Trie* node = this;
        for (char c : prefix) {
            int idx = c - 'a';
            if (!node->children[idx]) return false;
            node = node->children[idx];
        }
        return true;
    }
};
```

---

## 十五、其他经典（4 题）

### #406 根据身高重建队列

**题目**：people\[i\] = \[h, k\] 表示身高 h，前面有 k 个不低于自己的人，重建队列

```cpp
class Solution {
public:
    vector<vector<int>> reconstructQueue(vector<vector<int>>& people) {
        sort(people.begin(), people.end(), [](vector<int>& a, vector<int>& b) {
            return a[0] > b[0] || (a[0] == b[0] && a[1] < b[1]);
        });
        vector<vector<int>> res;
        for (auto& p : people) {
            res.insert(res.begin() + p[1], p);
        }
        return res;
    }
};
```

### #461 汉明距离

**题目**：两个整数的二进制不同位的个数

```cpp
class Solution {
public:
    int hammingDistance(int x, int y) {
        int xorVal = x ^ y;
        int count = 0;
        while (xorVal) {
            count += xorVal & 1;
            xorVal >>= 1;
        }
        return count;
    }
};
```

### #763 划分字母区间

**题目**：将字符串划分为尽可能多的片段，每个字母只在一个片段中出现

```cpp
class Solution {
public:
    vector<int> partitionLabels(string s) {
        vector<int> last(26, 0);
        for (int i = 0; i < s.size(); i++) last[s[i] - 'a'] = i;
        
        vector<int> res;
        int start = 0, end = 0;
        for (int i = 0; i < s.size(); i++) {
            end = max(end, last[s[i] - 'a']);
            if (i == end) {
                res.push_back(end - start + 1);
                start = i + 1;
            }
        }
        return res;
    }
};
```

### #1046 最后一块石头的重量

**题目**：每次取两块最重的石头相撞，返回最后剩下的重量

```cpp
class Solution {
public:
    int lastStoneWeight(vector<int>& stones) {
        priority_queue<int> pq(stones.begin(), stones.end());
        while (pq.size() > 1) {
            int y = pq.top(); pq.pop();
            int x = pq.top(); pq.pop();
            if (x != y) pq.push(y - x);
        }
        return pq.empty() ? 0 : pq.top();
    }
};
```

---

## 附录：完整模块与题号一览

| 模块 | 题号与题目 |
| --- | --- |
| **哈希表** | #1 两数之和、#49 字母异位词分组、#128 最长连续序列、#136 只出现一次的数字 |
| **双指针** | #283 移动零、#11 盛最多水的容器、#15 三数之和、#42 接雨水 |
| **滑动窗口** | #3 无重复字符的最长子串、#76 最小覆盖子串、#438 找到字符串中所有字母异位词 |
| **数组/前缀和/矩阵** | #53 最大子数组和、#56 合并区间、#238 除自身以外数组的乘积、#48 旋转图像、#54 螺旋矩阵、#73 矩阵置零、#169 多数元素、#189 轮转数组、#240 搜索二维矩阵 II、#287 寻找重复数、#448 找到所有数组中消失的数字、#560 和为 K 的子数组、#581 最短无序连续子数组 |
| **栈/单调栈** | #20 有效的括号、#155 最小栈、#84 柱状图中最大的矩形、#239 滑动窗口最大值、#394 字符串解码、#739 每日温度 |
| **二分查找** | #4 寻找两个正序数组的中位数、#33 搜索旋转排序数组、#34 在排序数组中查找元素的第一个和最后一个位置 |
| **链表** | #21 合并两个有序链表、#141 环形链表、#142 环形链表 II、#160 相交链表、#206 反转链表、#19 删除链表的倒数第 N 个节点、#2 两数相加、#148 排序链表、#234 回文链表 |
| **二叉树** | #94 二叉树的中序遍历、#98 验证二叉搜索树、#101 对称二叉树、#102 二叉树的层序遍历、#104 二叉树的最大深度、#105 从前序与中序遍历构造二叉树、#108 将有序数组转换为二叉搜索树、#110 平衡二叉树、#112 路径总和、#226 翻转二叉树、#236 二叉树的最近公共祖先、#124 二叉树中的最大路径和、#337 打家劫舍 III、#437 路径总和 III、#538 把二叉搜索树转换为累加树、#543 二叉树的直径、#617 合并二叉树、#297 二叉树的序列化与反序列化 |
| **回溯** | #17 电话号码的字母组合、#22 括号生成、#39 组合总和、#46 全排列、#78 子集 |
| **堆** | #23 合并 K 个升序链表、#215 数组中的第 K 个最大元素、#347 前 K 个高频元素 |
| **贪心** | #55 跳跃游戏、#45 跳跃游戏 II、#134 加油站 |
| **动态规划** | #70 爬楼梯、#62 不同路径、#64 最小路径和、#300 最长递增子序列、#198 打家劫舍、#213 打家劫舍 II、#322 零钱兑换、#416 分割等和子集、#121 买卖股票的最佳时机、#139 单词拆分、#152 乘积最大子数组、#279 完全平方数、#309 最佳买卖股票时机含冷冻期、#338 比特位计数、#494 目标和、#647 回文子串、#1143 最长公共子序列、#5 最长回文子串、#221 最大正方形 |
| **图/BFS-DFS** | #200 岛屿数量、#207 课程表、#994 腐烂的橘子、#399 除法求值 |
| **设计/数据结构** | #146 LRU 缓存、#208 实现 Trie（前缀树） |
| **其他经典** | #406 根据身高重建队列、#461 汉明距离、#763 划分字母区间、#1046 最后一块石头的重量 |

---
