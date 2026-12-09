<?php

namespace App\Models;

use Illuminate\Database\Eloquent\Factories\HasFactory;
use Illuminate\Database\Eloquent\Model;

class Menu extends Model
{
    use HasFactory;

    protected $fillable = [
        'name',
        'description',
        'nutrition_fact',
        'price',
        'stock',
        'image_path',
        'categories_id',
    ];

    public function getImageUrlAttribute(): string
    {
        $imagePath = trim((string) $this->getAttribute('image_path'), '/');
        $imagePath = preg_replace('#^(?:public/)?storage/#', '', $imagePath) ?? $imagePath;
        $paths = array_unique([$imagePath, 'images/' . ltrim($imagePath, '/')]);

        foreach ($paths as $path) {
            if ($path === '') {
                continue;
            }

            $filename = pathinfo($path, PATHINFO_FILENAME);
            $directory = dirname($path);
            $directory = $directory === '.' ? '' : $directory . '/';
            $filenames = $filename === 'es-teh' ? [$filename, 'esteh'] : [$filename];
            $extension = pathinfo($path, PATHINFO_EXTENSION);
            $extensions = array_unique(array_filter([$extension, 'jpg', 'jpeg', 'png', 'webp']));

            foreach ($filenames as $candidateName) {
                foreach ($extensions as $candidateExtension) {
                    $candidate = 'storage/' . $directory . $candidateName . '.' . $candidateExtension;

                    if (is_file(public_path($candidate))) {
                        return asset($candidate);
                    }
                }
            }
        }

        return asset('storage/images/categories/main_course.jpg');
    }

    public function category()
    {
        return $this->belongsTo(Category::class, 'categories_id');
    }

    public function ingredients()
    {
        return $this->belongsToMany(Ingredient::class, 
        'menus_has_ingredients', 'menus_id',
         'ingredients_id');
    }

    public function orders()
    {
        return $this->hasMany(Order::class, 'menus_id');
    }
    
}