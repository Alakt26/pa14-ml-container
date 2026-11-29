#!/bin/sh
set -e

# запустили через --user - значит пользователь сам всё решил
if [ "$(id -u)" != "0" ]; then
    exec "$@"
fi

out=/app/out

# обычный случай (docker desktop, colima, папка из образа): appuser может писать в out
if setpriv --reuid=appuser --regid=appuser --init-groups touch "$out/.write_test" 2>/dev/null; then
    rm -f "$out/.write_test"
    exec setpriv --reuid=appuser --regid=appuser --init-groups "$@"
fi

# linux: out принадлежит пользователю хоста с другим uid - работаем от его имени,
# тогда и файлы на хосте останутся его, а не root
owner=$(stat -c %u "$out")
if [ "$owner" != "0" ]; then
    exec setpriv --reuid="$owner" --regid="$(stat -c %g "$out")" --clear-groups "$@"
fi

# папку out создал сам docker от root - тут без root никак
exec "$@"
