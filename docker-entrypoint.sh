#!/bin/sh
set -e

# запустили через --user - значит пользователь сам всё решил
if [ "$(id -u)" != "0" ]; then
    exec "$@"
fi

# папку берём ту же, что и train.py
out=${OUT_DIR:-/app/out}
mkdir -p "$out" 2>/dev/null || true

# обычный случай (docker desktop, colima, папка из образа): appuser может писать в out
if setpriv --reuid=appuser --regid=appuser --init-groups touch "$out/.write_test" 2>/dev/null; then
    rm -f "$out/.write_test"
    exec setpriv --reuid=appuser --regid=appuser --init-groups --no-new-privs "$@"
fi

# linux: out принадлежит пользователю хоста с другим uid - работаем от его имени,
# тогда и файлы на хосте останутся его, а не root
owner=$(stat -c %u "$out" 2>/dev/null || echo 0)
if [ "$owner" != "0" ]; then
    exec setpriv --reuid="$owner" --regid="$(stat -c %g "$out")" --clear-groups --no-new-privs "$@"
fi

# папку out создал сам docker от root - тут без root никак
exec "$@"
