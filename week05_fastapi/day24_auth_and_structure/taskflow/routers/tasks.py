from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

import crud
from database import get_db
from models import UserModel
from schemas import TaskCreate, TaskOut, TaskUpdate
from security import get_current_user

router = APIRouter(prefix="/tasks", tags=["tasks"])


@router.post("", response_model=TaskOut, status_code=status.HTTP_201_CREATED)
def create_task(data: TaskCreate, db: Session = Depends(get_db), user: UserModel = Depends(get_current_user)):
    return crud.create_task(db, data, owner_id=user.id)


@router.get("", response_model=list[TaskOut])
def list_tasks(
    done: bool | None = None,
    skip: int = Query(0, ge=0),
    limit: int = Query(10, ge=1, le=100),
    db: Session = Depends(get_db),
    user: UserModel = Depends(get_current_user),
):
    return crud.list_tasks(db, user.id, done, skip, limit)


@router.get("/{task_id}", response_model=TaskOut)
def get_task(task_id: int, db: Session = Depends(get_db), user: UserModel = Depends(get_current_user)):
    return crud.get_task(db, task_id, user.id)


@router.patch("/{task_id}", response_model=TaskOut)
def update_task(task_id: int, data: TaskUpdate, db: Session = Depends(get_db),
                user: UserModel = Depends(get_current_user)):
    return crud.update_task(db, task_id, user.id, data)


@router.delete("/{task_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_task(task_id: int, db: Session = Depends(get_db), user: UserModel = Depends(get_current_user)):
    crud.delete_task(db, task_id, user.id)
